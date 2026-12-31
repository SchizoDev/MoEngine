#include "models/muse_glimmer/model.hpp"

#include "moengine/core/fp8_bits.hpp"
#include "moengine/core/gpu_mem_info.hpp"
#include "moengine/core/on_device.hpp"
#include "moengine/core/residency_ladder.hpp"
#include "moengine/dense/model.hpp"
#include "moengine/kernels/nvfp4_planes.hpp"
#include "moengine/log.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/model/forwarding_session.hpp"
#include "moengine/platform/memory.hpp"
#include "moengine/plugins/format_plugin.hpp"
#include "moengine/plugins/gpu_dispatch.hpp"
#include "moengine/safetensors/checkpoint_probe.hpp"
#include "moengine/safetensors/quant_pack.hpp"
#include "moengine/safetensors/reader.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace moengine::models::muse_glimmer {
namespace {

namespace fs = std::filesystem;
namespace st = moengine::safetensors;
namespace json = moengine::core;

constexpr int kTypeNvfp4Planes = 45;
constexpr int kTypeNvfp4PlanesW4A16 = 46;
constexpr int kTypeBf16 = 30;

const json::Json* member(const json::Json* o, const char* k) {
    return o != nullptr && o->is_object() ? o->get(k) : nullptr;
}
std::string string_of(const json::Json* v, const std::string& def = {}) {
    return v != nullptr && v->is_string() ? v->s : def;
}
int64_t int_of(const json::Json* v, int64_t def = 0) {
    return v != nullptr && v->is_number() ? v->i64() : def;
}
double num_of(const json::Json* v, double def = 0.0) {
    return v != nullptr && v->is_number() ? v->num() : def;
}

bool read_text(const std::string& path, std::string& out, std::string& err) {
    std::vector<uint8_t> raw;
    if (!core::read_range(core::FileRange(path), raw, err)) return false;
    out.assign(raw.begin(), raw.end());
    return true;
}

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }
int64_t align128(int64_t v) { return (v + 127) / 128 * 128; }

struct Cursor {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    void* take(uint64_t n) {
        const uint64_t at = align_up(used, 256);
        used = at + n;
        return base + at;
    }
    template <class T> T* take(size_t n) { return static_cast<T*>(take(n * sizeof(T))); }
};

struct Stager {
    uint8_t* buf = nullptr;
    size_t cap = 16ull << 20;
    bool init(std::string& err) {
        if (cudaHostAlloc(&buf, cap, cudaHostAllocDefault) != cudaSuccess) {
            err = "muse_glimmer: cannot allocate the pinned staging buffer";
            buf = nullptr;
            return false;
        }
        return true;
    }
    ~Stager() { if (buf) cudaFreeHost(buf); }
    bool copy(const st::ShardIndex& idx, const std::string& name, void* dst, uint64_t off, uint64_t bytes,
              std::string& err) const {
        std::string shard;
        const st::TensorEntry* te = idx.find(name, &shard);
        if (te == nullptr) { err = "muse_glimmer: missing tensor " + name; return false; }
        if (off + bytes > te->nbytes()) { err = "muse_glimmer: tensor " + name + " is too short"; return false; }
        for (uint64_t done = 0; done < bytes;) {
            const uint64_t n = std::min<uint64_t>(cap, bytes - done);
            if (!st::stream_range_dontneed(shard, te->file_offset + off + done, n, buf, err)) return false;
            if (cudaMemcpy((uint8_t*) dst + done, buf, (size_t) n, cudaMemcpyHostToDevice) != cudaSuccess) {
                const cudaError_t e = cudaGetLastError();
                err = "muse_glimmer: upload of " + name + " failed at " + std::to_string(done) + "/" +
                      std::to_string(bytes) + " chunk " + std::to_string(n) + ": " + cudaGetErrorString(e);
                return false;
            }
            done += n;
        }
        return true;
    }
    bool copy_host(const st::ShardIndex& idx, const std::string& name, void* dst, uint64_t off, uint64_t bytes,
                   std::string& err) const {
        std::string shard;
        const st::TensorEntry* te = idx.find(name, &shard);
        if (te == nullptr) { err = "muse_glimmer: missing tensor " + name; return false; }
        if (off + bytes > te->nbytes()) { err = "muse_glimmer: tensor " + name + " is too short"; return false; }
        return st::stream_range_dontneed(shard, te->file_offset + off, bytes, dst, err);
    }
};

const st::TensorEntry* want(const st::ShardIndex& idx, const std::string& name, st::Dtype dtype,
                            std::initializer_list<int64_t> shape, std::string& err) {
    const st::TensorEntry* t = idx.find(name);
    if (t == nullptr) { err = "muse_glimmer: missing tensor " + name; return nullptr; }
    if (t->dtype != dtype) { err = "muse_glimmer: " + name + ": unexpected dtype " + st::dtype_name(t->dtype); return nullptr; }
    if (t->shape.size() != shape.size()) { err = "muse_glimmer: " + name + ": unexpected shape"; return nullptr; }
    size_t i = 0;
    for (int64_t d : shape)
        if (t->shape[i++] != d) { err = "muse_glimmer: " + name + ": unexpected shape"; return nullptr; }
    return t;
}

bool load_planes(const st::ShardIndex& idx, const Stager& stg, Cursor& cur, const std::string& prefix, int64_t rows,
                 int64_t cols, dense::Linear& out, std::string& err, int type = kTypeNvfp4Planes) {
    if (rows <= 0 || cols <= 0 || cols % 64 != 0) {
        err = "muse_glimmer: bad matrix geometry at " + prefix;
        return false;
    }
    const int64_t rp = align128(rows);
    const std::string wn = prefix + ".weight", sn = prefix + ".weight_scale", gn = prefix + ".weight_scale_2";
    const st::TensorEntry* tw = want(idx, wn, st::Dtype::U8, {rows, cols / 2}, err);
    const st::TensorEntry* ts = want(idx, sn, st::Dtype::F8_E4M3, {rows, cols / 16}, err);
    if (tw == nullptr || ts == nullptr) return false;
    const st::TensorEntry* g = idx.find(gn);
    if (g == nullptr || g->dtype != st::Dtype::F32 || !(g->shape.empty() || (g->shape.size() == 1 && g->shape[0] == 1)) ||
        g->nbytes() != 4) {
        err = "muse_glimmer: " + gn + ": expected an F32 scalar";
        return false;
    }
    const size_t plane_bytes = kernels::nvfp4p::bytes(rp, cols);
    uint8_t* dst = static_cast<uint8_t*>(cur.take(plane_bytes));
    if (rp != rows && cudaMemset(dst, 0, plane_bytes) != cudaSuccess) {
        err = "muse_glimmer: cannot clear padded " + prefix;
        return false;
    }
    if (!stg.copy(idx, wn, dst, 0, (uint64_t) rows * (cols / 2), err)) return false;
    const size_t groups = (size_t) (cols / 16);
    std::vector<uint8_t> raw((size_t) rows * groups);
    if (!stg.copy_host(idx, sn, raw.data(), 0, raw.size(), err)) return false;
    std::vector<uint8_t> scatter((size_t) rp * groups, 0);
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* src = raw.data() + (size_t) r * groups;
        for (int64_t j = 0; j < cols / 16; ++j)
            scatter[(size_t) kernels::nvfp4p::scale_index(r, j, cols)] = src[(size_t) j];
    }
    if (cudaMemcpy(dst + (size_t) rp * (size_t) (cols / 2), scatter.data(), scatter.size(), cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        err = "muse_glimmer: uploading scales of " + prefix + " failed";
        return false;
    }
    float* sdev = static_cast<float*>(cur.take(4));
    float scalar = 0.0f;
    if (!stg.copy_host(idx, gn, &scalar, 0, 4, err)) return false;
    if (cudaMemcpy(sdev, &scalar, 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "muse_glimmer: uploading " + gn + " failed";
        return false;
    }
    out = dense::Linear{};
    out.type = type;
    out.w = dst;
    out.rows = rp;
    out.cols = cols;
    out.scale = sdev;
    return true;
}

const float* load_norm(const st::ShardIndex& idx, const Stager& stg, Cursor& cur, const std::string& name, int64_t n,
                       float offset, std::string& err) {
    const st::TensorEntry* t = want(idx, name, st::Dtype::BF16, {n}, err);
    if (t == nullptr) return nullptr;
    std::vector<uint8_t> raw((size_t) n * 2);
    if (!stg.copy_host(idx, name, raw.data(), 0, raw.size(), err)) return nullptr;
    std::vector<float> f((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, raw.data() + (size_t) i * 2, 2);
        f[(size_t) i] = st::bf16_to_f32(h) + offset;
    }
    float* dev = static_cast<float*>(cur.take((size_t) n * 4));
    if (cudaMemcpy(dev, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "muse_glimmer: uploading " + name + " failed";
        return nullptr;
    }
    return dev;
}

uint64_t embed_arena_bytes_for(const MuseConfig& c) {
    uint64_t off = 0;
    auto take = [&](uint64_t n) { off = align_up(off, 256) + n; };
    const int64_t H = c.hidden;
    take((uint64_t) c.vocab * (H / 2));
    take((uint64_t) c.vocab * (H / 16));
    take(4);
    return align_up(off, 256);
}

uint64_t arena_bytes_for(const MuseConfig& c, bool include_embed = true) {
    uint64_t off = 0;
    auto take = [&](uint64_t n) { off = align_up(off, 256) + n; };
    const int64_t H = c.hidden, F = c.intermediate, Q = c.n_head * c.head_dim, KV = c.n_kv * c.head_dim;
    const int64_t head_pad = align128(c.vocab);
    (void) Q;
    (void) KV;
    for (int64_t i = 0; i < c.layers; ++i) {
        const std::pair<int64_t, int64_t> mats[] = {{c.n_head * c.head_dim, H}, {c.n_kv * c.head_dim, H},
                                                     {c.n_kv * c.head_dim, H}, {H, c.n_head * c.head_dim},
                                                     {c.n_head * c.head_dim, H}, {F, H}, {F, H}, {H, F}};
        for (const auto& [rows, cols] : mats) {
            take(kernels::nvfp4p::bytes(align128(rows), cols));
            take(4);
        }
        for (int n = 0; n < 4; ++n) take((uint64_t) H * 4);
    }
    take(kernels::nvfp4p::bytes(head_pad, H));
    take(4);
    if (include_embed) {
        take((uint64_t) c.vocab * (H / 2));
        take((uint64_t) c.vocab * (H / 16));
        take(4);
    }
    take((uint64_t) c.head_dim * 4 * 2);
    take((uint64_t) H * 4);
    take((uint64_t) H * 4);
    return off;
}

bool read_json_file(const fs::path& path, json::Json& out, std::string& err) {
    std::string text;
    if (!read_text(path.string(), text, err)) return false;
    if (!core::parse_json(text.data(), text.size(), out, err) || !out.is_object()) {
        err = path.string() + ": " + (err.empty() ? "not a JSON object" : err);
        return false;
    }
    return true;
}

struct MuseAssistantConfig {
    int64_t layers = 0, hidden = 0, vocab = 0, ff = 0, n_head = 0, n_kv = 0, head_dim = 0;
    int64_t sliding_window = 0, block = 0, mask_id = 0, conv_kernel = 0, conv_group = 0, rank = 0, top_k = 0;
    double theta = 0.0, eps = 0.0;
    std::vector<int> targets;
};

bool load_assistant_config(const std::string& dir, const MuseConfig& target, MuseAssistantConfig& a, std::string& err) {
    const fs::path root(dir);
    json::Json cfg, qcfg;
    if (!read_json_file(root / "config.json", cfg, err)) return false;
    bool arch_ok = false;
    if (const json::Json* archs = member(&cfg, "architectures"); archs != nullptr && archs->is_array()) {
        for (const json::Json& x : archs->items)
            if (x.is_string() && x.s == "DFlash2DraftModel") arch_ok = true;
    }
    if (!arch_ok) {
        err = dir + ": architectures does not name DFlash2DraftModel";
        return false;
    }
    a.layers = int_of(member(&cfg, "num_hidden_layers"));
    a.hidden = int_of(member(&cfg, "hidden_size"));
    a.vocab = int_of(member(&cfg, "vocab_size"));
    a.ff = int_of(member(&cfg, "intermediate_size"));
    a.n_head = int_of(member(&cfg, "num_attention_heads"));
    a.n_kv = int_of(member(&cfg, "num_key_value_heads"));
    a.head_dim = int_of(member(&cfg, "head_dim"));
    a.sliding_window = int_of(member(&cfg, "sliding_window"));
    a.eps = num_of(member(&cfg, "rms_norm_eps"), 1e-5);
    a.theta = num_of(member(&cfg, "rope_theta"), 0.0);
    if (const json::Json* rp = member(&cfg, "rope_parameters"); rp != nullptr) {
        const double t = num_of(member(rp, "rope_theta"), 0.0);
        if (t > 0.0) a.theta = t;
        const std::string rt = string_of(member(rp, "rope_type"), "default");
        if (rt != "default") {
            err = "muse_glimmer assistant: unsupported rope_type '" + rt + "'";
            return false;
        }
    }
    if (a.hidden != target.hidden || a.vocab != target.vocab || a.ff != target.intermediate) {
        err = "muse_glimmer assistant: dimensions do not match the target checkpoint";
        return false;
    }
    if (a.layers <= 0 || a.ff <= 0 || a.n_head <= 0 || a.n_kv <= 0 || a.head_dim != 128 ||
        a.n_head % a.n_kv != 0 || a.n_head / a.n_kv > kernels::kGqaMaxGroup) {
        err = "muse_glimmer assistant: unsupported drafter geometry";
        return false;
    }
    if (string_of(member(&cfg, "hidden_act"), "silu") != "silu" || string_of(member(&cfg, "model_type"), "qwen3") != "qwen3") {
        err = "muse_glimmer assistant: unsupported model configuration";
        return false;
    }
    if (member(&cfg, "attention_bias") != nullptr &&
        member(&cfg, "attention_bias")->type == json::Json::Type::Bool && member(&cfg, "attention_bias")->b) {
        err = "muse_glimmer assistant: attention_bias is not supported";
        return false;
    }
    if (member(&cfg, "tie_word_embeddings") != nullptr &&
        member(&cfg, "tie_word_embeddings")->type == json::Json::Type::Bool && member(&cfg, "tie_word_embeddings")->b) {
        err = "muse_glimmer assistant: tied embeddings are not supported";
        return false;
    }
    if (const json::Json* causal = member(&cfg, "is_causal");
        causal != nullptr && causal->type == json::Json::Type::Bool && causal->b) {
        err = "muse_glimmer assistant: is_causal must be false";
        return false;
    }
    if (const json::Json* lt = member(&cfg, "layer_types"); lt != nullptr && lt->is_array()) {
        if ((int64_t) lt->items.size() != a.layers) {
            err = "muse_glimmer assistant: layer_types does not cover the layers";
            return false;
        }
        for (const json::Json& x : lt->items)
            if (!x.is_string() || x.s != "sliding_attention") {
                err = "muse_glimmer assistant: only sliding_attention layers are supported";
                return false;
            }
    }
    const json::Json* dc = member(&cfg, "dflash_config");
    if (dc == nullptr || !dc->is_object()) {
        err = "muse_glimmer assistant: dflash_config is missing";
        return false;
    }
    a.block = int_of(member(dc, "block_size"));
    a.mask_id = int_of(member(dc, "mask_token_id"));
    a.conv_kernel = int_of(member(dc, "conv_kernel_size"));
    a.conv_group = int_of(member(dc, "conv_group_size"));
    a.rank = int_of(member(dc, "selector_rank"));
    a.top_k = int_of(member(dc, "selector_top_k"));
    if (const json::Json* tl = member(dc, "target_layer_ids"); tl != nullptr && tl->is_array()) {
        for (const json::Json& x : tl->items) {
            const int64_t t = x.is_number() ? x.i64() : -1;
            if (t < 0 || t >= target.layers) {
                err = "muse_glimmer assistant: target_layer_ids is out of range";
                return false;
            }
            if (!a.targets.empty() && t <= a.targets.back()) {
                err = "muse_glimmer assistant: target_layer_ids must be strictly increasing";
                return false;
            }
            a.targets.push_back((int) t);
        }
    }
    if (a.block < 2 || a.block > 16 || a.mask_id < 0 || a.mask_id >= target.vocab || a.conv_kernel != 2 ||
        a.conv_group <= 0 || target.hidden % a.conv_group != 0 || a.rank <= 0 || a.rank % 32 != 0 || a.rank > 1024 ||
        a.top_k <= 0 || a.top_k > 64 || a.sliding_window <= 0 || a.targets.empty() || a.theta <= 0.0 || a.eps <= 0.0) {
        err = "muse_glimmer assistant: unsupported dflash_config geometry";
        return false;
    }
    if (!fs::is_regular_file(root / "hf_quant_config.json") ||
        !read_json_file(root / "hf_quant_config.json", qcfg, err))
        return false;
    const json::Json* q = member(&qcfg, "quantization");
    if (q == nullptr || string_of(member(q, "quant_algo")) != "W4A16_NVFP4" || int_of(member(q, "group_size")) != 16 ||
        (member(q, "kv_cache_quant_algo") != nullptr &&
         member(q, "kv_cache_quant_algo")->type != json::Json::Type::Null)) {
        err = "muse_glimmer assistant: expected ModelOpt W4A16_NVFP4 (group 16) with no KV quantization";
        return false;
    }
    return true;
}

uint64_t assistant_arena_bytes(const MuseAssistantConfig& a, const MuseConfig& c) {
    uint64_t off = 0;
    auto take = [&](uint64_t n) { off = align_up(off, 256) + n; };
    const int64_t H = c.hidden, F = a.ff, Q = a.n_head * a.head_dim, KV = a.n_kv * a.head_dim;
    const int64_t conv_rows = 2LL * a.conv_kernel * (H / a.conv_group);
    for (int64_t i = 0; i < a.layers; ++i) {
        for (const auto& [rows, cols] : {std::pair<int64_t,int64_t>{Q,H}, {KV,H}, {KV,H}, {H,Q}, {F,H}, {F,H}, {H,F}}) {
            take(kernels::nvfp4p::bytes(align128(rows), cols));
            take(4);
        }
        take((uint64_t) conv_rows * H * 2);
        take((uint64_t) conv_rows * H * 2);
        take((uint64_t) H * 4 * 2);
        take((uint64_t) a.head_dim * 4 * 2);
        take((uint64_t) 4 * H * 4);
        take((uint64_t) 4 * H * 4);
    }
    for (size_t i = 0; i < a.targets.size(); ++i) {
        take(kernels::nvfp4p::bytes(align128(H), H));
        take(4);
    }
    take((uint64_t) a.rank * H * 2);
    take((uint64_t) 2 * a.vocab * a.rank * 2);
    take((uint64_t) H * 4 * 2);
    return off + 4096;
}

const uint16_t* load_bf16_raw(const st::ShardIndex& idx, const Stager& stg, Cursor& cur, const std::string& name,
                              std::initializer_list<int64_t> shape, std::string& err) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    const st::TensorEntry* t = want(idx, name, st::Dtype::BF16, shape, err);
    if (t == nullptr) return nullptr;
    uint8_t* dst = static_cast<uint8_t*>(cur.take((size_t) n * 2));
    if (!stg.copy(idx, name, dst, 0, (uint64_t) n * 2, err)) return nullptr;
    return reinterpret_cast<const uint16_t*>(dst);
}

const float* load_bf16_f32(const st::ShardIndex& idx, const Stager& stg, Cursor& cur, const std::string& name,
                           std::initializer_list<int64_t> shape, std::string& err) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    const st::TensorEntry* t = want(idx, name, st::Dtype::BF16, shape, err);
    if (t == nullptr) return nullptr;
    std::vector<uint8_t> raw((size_t) n * 2);
    if (!stg.copy_host(idx, name, raw.data(), 0, raw.size(), err)) return nullptr;
    std::vector<float> f((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, raw.data() + (size_t) i * 2, 2);
        f[(size_t) i] = st::bf16_to_f32(h);
    }
    float* dev = static_cast<float*>(cur.take((size_t) n * 4));
    if (cudaMemcpy(dev, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "muse_glimmer assistant: uploading " + name + " failed";
        return nullptr;
    }
    return dev;
}

bool load_bf16_linear(const st::ShardIndex& idx, const Stager& stg, Cursor& cur, const std::string& name,
                      int64_t rows, int64_t cols, dense::Linear& out, std::string& err) {
    const st::TensorEntry* t = want(idx, name, st::Dtype::BF16, {rows, cols}, err);
    if (t == nullptr) return false;
    uint8_t* dst = static_cast<uint8_t*>(cur.take((size_t) rows * (size_t) cols * 2));
    if (!stg.copy(idx, name, dst, 0, (uint64_t) rows * (uint64_t) cols * 2, err)) return false;
    out = dense::Linear{};
    out.type = kTypeBf16;
    out.w = dst;
    out.rows = rows;
    out.cols = cols;
    return true;
}

// One ModelOpt NVFP4 row-major matrix's column block [col0, col0 + cols) is split into a plane matrix rows x cols. The
// global scale is the source tensor's scalar; codes and per-16 scale bytes are copied verbatim (no re-quantization).
bool load_planes_slice(const st::ShardIndex& idx, const Stager& stg, Cursor& cur, const std::string& wname,
                       const std::string& sname, const std::string& gname, int64_t rows, int64_t full_cols,
                       int64_t col0, int64_t cols, dense::Linear& out, std::string& err) {
    const st::TensorEntry* tw = want(idx, wname, st::Dtype::U8, {rows, full_cols / 2}, err);
    const st::TensorEntry* ts = want(idx, sname, st::Dtype::F8_E4M3, {rows, full_cols / 16}, err);
    if (tw == nullptr || ts == nullptr) return false;
    const st::TensorEntry* g = idx.find(gname);
    if (g == nullptr || g->dtype != st::Dtype::F32 || !(g->shape.empty() || (g->shape.size() == 1 && g->shape[0] == 1)) ||
        g->nbytes() != 4) {
        err = "muse_glimmer assistant: " + gname + ": expected an F32 scalar";
        return false;
    }
    std::vector<uint8_t> codes((size_t) rows * (size_t) (full_cols / 2));
    std::vector<uint8_t> scales((size_t) rows * (size_t) (full_cols / 16));
    if (!stg.copy_host(idx, wname, codes.data(), 0, codes.size(), err) ||
        !stg.copy_host(idx, sname, scales.data(), 0, scales.size(), err))
        return false;
    float scalar = 0.0f;
    if (!stg.copy_host(idx, gname, &scalar, 0, 4, err)) return false;
    const uint64_t plane_bytes = kernels::nvfp4p::bytes(align128(rows), cols);
    uint8_t* dst = static_cast<uint8_t*>(cur.take(plane_bytes));
    if (align128(rows) != rows && cudaMemset(dst, 0, plane_bytes) != cudaSuccess) {
        err = "muse_glimmer assistant: cannot clear padded " + wname;
        return false;
    }
    const size_t full_row = (size_t) (full_cols / 2), slice_row = (size_t) (cols / 2);
    std::vector<uint8_t> slice((size_t) rows * slice_row);
    for (int64_t r = 0; r < rows; ++r)
        std::memcpy(slice.data() + (size_t) r * slice_row,
                    codes.data() + (size_t) r * full_row + (size_t) (col0 / 2), slice_row);
    if (cudaMemcpy(dst, slice.data(), slice.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "muse_glimmer assistant: uploading " + wname + " failed";
        return false;
    }
    const size_t groups = (size_t) (cols / 16), full_groups = (size_t) (full_cols / 16);
    std::vector<uint8_t> scatter((size_t) rows * groups, 0);
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* src = scales.data() + (size_t) r * full_groups + (size_t) (col0 / 16);
        for (int64_t j = 0; j < cols / 16; ++j)
            scatter[(size_t) kernels::nvfp4p::scale_index(r, j, cols)] = src[(size_t) j];
    }
    if (cudaMemcpy(dst + kernels::nvfp4p::scale_offset(align128(rows), cols), scatter.data(), scatter.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "muse_glimmer assistant: uploading scales of " + wname + " failed";
        return false;
    }
    float* sdev = static_cast<float*>(cur.take(4));
    if (cudaMemcpy(sdev, &scalar, 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "muse_glimmer assistant: uploading " + gname + " failed";
        return false;
    }
    out = dense::Linear{};
    out.type = kTypeNvfp4PlanesW4A16;
    out.w = dst;
    out.rows = align128(rows);
    out.cols = cols;
    out.scale = sdev;
    return true;
}

}  // namespace

bool load_config_json(const std::string& text, MuseConfig& cfg, std::string& err) {
    json::Json root;
    if (!core::parse_json(text.data(), text.size(), root, err) || !root.is_object()) {
        err = "muse_glimmer: config.json: " + (err.empty() ? "not an object" : err);
        return false;
    }
    const json::Json* tc = member(&root, "text_config");
    if (tc == nullptr || !tc->is_object()) tc = &root;
    cfg = MuseConfig{};
    const std::string mt = string_of(member(tc, "model_type"), string_of(member(&root, "model_type")));
    if (mt.rfind("muse_glimmer", 0) != 0) {
        err = "muse_glimmer: config model_type is '" + mt + "', expected muse_glimmer";
        return false;
    }
    cfg.layers = int_of(member(tc, "num_hidden_layers"));
    cfg.hidden = int_of(member(tc, "hidden_size"));
    cfg.intermediate = int_of(member(tc, "intermediate_size"));
    cfg.vocab = int_of(member(tc, "vocab_size"));
    cfg.max_positions = int_of(member(tc, "max_position_embeddings"));
    cfg.n_head = int_of(member(tc, "num_attention_heads"));
    cfg.n_kv = int_of(member(tc, "num_key_value_heads"));
    cfg.head_dim = int_of(member(tc, "head_dim"));
    cfg.sliding_window = int_of(member(tc, "sliding_window"));
    cfg.rms_eps = num_of(member(tc, "rms_norm_eps"), 1e-5);
    cfg.post_eps = num_of(member(tc, "post_norm_eps"), 1e-8);
    cfg.qk_scale = num_of(member(tc, "qk_scale_factor"), 0.0);
    cfg.logit_scale = num_of(member(tc, "output_multiplier"), 1.0);
    cfg.logit_softcap = num_of(member(tc, "final_logit_softcapping"), 0.0);
    cfg.rope_theta = 500000.0;
    if (const json::Json* rp = member(tc, "rope_parameters"); rp != nullptr) {
        const double t = num_of(member(rp, "rope_theta"), 0.0);
        if (t > 0.0) cfg.rope_theta = t;
    }
    if (const json::Json* lt = member(tc, "layer_types"); lt != nullptr && lt->is_array()) {
        for (const json::Json& x : lt->items) cfg.layer_types.push_back(x.is_string() ? x.s : std::string());
        if (lt->count > lt->items.size())
            err = "muse_glimmer: layer_types is truncated in config.json";
    }
    if (const json::Json* lr = member(tc, "layer_rope_theta"); lr != nullptr && lr->is_array()) {
        for (const json::Json& x : lr->items) cfg.layer_rope_theta.push_back(x.is_number() ? x.num() : 0.0);
        if (lr->count > lr->items.size() && err.empty()) err = "muse_glimmer: layer_rope_theta is truncated in config.json";
    }
    cfg.image_token_id = int_of(member(&root, "image_token_id"), cfg.image_token_id);
    cfg.video_token_id = int_of(member(&root, "video_token_id"), cfg.video_token_id);
    const json::Json* vc = member(&root, "vision_config");
    cfg.vision_present = vc != nullptr && vc->is_object();
    if (cfg.vision_present) {
        VisionConfig& v = cfg.vision;
        v.hidden = (int) int_of(member(vc, "hidden_size"), v.hidden);
        v.intermediate = (int) int_of(member(vc, "intermediate_size"), v.intermediate);
        v.layers = (int) int_of(member(vc, "num_hidden_layers"), v.layers);
        v.heads = (int) int_of(member(vc, "num_attention_heads"), v.heads);
        v.head_dim = (int) int_of(member(vc, "head_dim"), v.heads > 0 ? v.hidden / v.heads : v.head_dim);
        v.patch = (int) int_of(member(vc, "patch_size"), v.patch);
        v.temporal = (int) int_of(member(vc, "patch_temporal"), int_of(member(vc, "temporal_patch_size"), v.temporal));
        v.merge = (int) int_of(member(vc, "merge_size"), v.merge);
        const int64_t mp = int_of(member(vc, "max_position_embeddings"), 0);
        v.pos_height = (int) int_of(member(vc, "pos_emb_height"), v.pos_height);
        v.pos_width = (int) int_of(member(vc, "pos_emb_width"), v.pos_width);
        if (member(vc, "pos_emb_height") == nullptr && mp > 0) {
            const int side = (int) std::llround(std::sqrt((double) mp));
            v.pos_height = side;
            v.pos_width = side;
        }
        v.norm_eps = num_of(member(vc, "layer_norm_eps"), v.norm_eps);
        v.rope_theta = 10000.0;
        if (const json::Json* rp = member(vc, "rope_parameters"); rp != nullptr) {
            const double t = num_of(member(rp, "rope_theta"), 0.0);
            if (t > 0.0) v.rope_theta = t;
        }
        if (const double t = num_of(member(vc, "rope_theta"), 0.0); t > 0.0) v.rope_theta = t;
        v.out_hidden = (int) int_of(member(&root, "out_hidden_size"), v.hidden * v.merge * v.merge);
        v.projector_hidden = (int) int_of(member(&root, "projector_hidden_size"), v.projector_hidden);
        v.text_hidden = (int) cfg.hidden;
        v.projector_act = string_of(member(&root, "projector_hidden_act"), v.projector_act);
        v.window_layer.clear();
        const json::Json* vlt = member(vc, "layer_types");
        if (vlt != nullptr && vlt->is_array()) {
            if ((int) vlt->items.size() != v.layers) {
                err = "muse_glimmer: vision_config.layer_types does not cover the vision layers";
                return false;
            }
            for (const json::Json& x : vlt->items) {
                if (!x.is_string() || (x.s != "window_attention" && x.s != "full_attention" && x.s != "sliding_attention")) {
                    err = "muse_glimmer: unsupported vision layer type";
                    return false;
                }
                v.window_layer.push_back(x.s == "window_attention" || x.s == "sliding_attention");
            }
        } else {
            for (int i = 0; i < v.layers; ++i)
                v.window_layer.push_back(!((i + 1) % 4 == 0 || i == v.layers - 1));
        }
    }
    if (!err.empty()) return false;
    if (!cfg.validate(err)) return false;
    return true;
}

bool load_config(const std::string& dir, MuseConfig& cfg, std::string& err) {
    std::string text;
    if (!read_text((fs::path(dir) / "config.json").string(), text, err)) {
        err = "muse_glimmer: config.json: " + err;
        return false;
    }
    return load_config_json(text, cfg, err);
}

bool MuseConfig::load(const std::string& dir, std::string& err) { return load_config(dir, *this, err); }

bool MuseConfig::validate(std::string& err) const {
    if (layers <= 0 || hidden <= 0 || intermediate <= 0 || vocab <= 0 || max_positions <= 0)
        return (err = "muse_glimmer: missing or invalid geometry in config.json"), false;
    if (hidden % 256 != 0 || intermediate % 256 != 0) return (err = "muse_glimmer: hidden/FF widths must be 256-aligned"), false;
    if (n_head <= 0 || n_kv <= 0 || n_head % n_kv != 0 || n_head / n_kv > kernels::kGqaMaxGroup)
        return (err = "muse_glimmer: unsupported GQA head layout"), false;
    if (head_dim != 128 && head_dim != 256) return (err = "muse_glimmer: unsupported head_dim"), false;
    if (qk_scale <= 0.0 || rms_eps <= 0.0 || post_eps <= 0.0)
        return (err = "muse_glimmer: invalid norm or QK scale"), false;
    if (sliding_window <= 0) return (err = "muse_glimmer: invalid sliding_window"), false;
    if ((int64_t) layer_types.size() != layers) return (err = "muse_glimmer: layer_types does not cover the layers"), false;
    if (!layer_rope_theta.empty() && (int64_t) layer_rope_theta.size() != layers)
        return (err = "muse_glimmer: layer_rope_theta does not cover the layers"), false;
    const int64_t Q = n_head * head_dim, KV = n_kv * head_dim;
    for (int64_t rows : {Q, KV, hidden, intermediate, align128(vocab)})
        if (rows <= 0 || align128(rows) != rows) return (err = "muse_glimmer: matrix rows must be 128-aligned"), false;
    for (int64_t cols : {hidden, Q, intermediate})
        if (cols % 64 != 0) return (err = "muse_glimmer: matrix cols must be 64-aligned"), false;
    if (vision_present && !vision.validate(err)) return false;
    return true;
}

namespace {

bool populate_layer(const st::ShardIndex& idx, const Stager& stg, Cursor& cur, const MuseConfig& cfg, int64_t i,
                    dense::Layer* L_out, std::string& err) {
    const int64_t H = cfg.hidden, F = cfg.intermediate, Q = cfg.n_head * cfg.head_dim, KV = cfg.n_kv * cfg.head_dim;
    dense::Layer scratch;
    dense::Layer& L = L_out ? *L_out : scratch;
    L.kind = dense::Mixer::Attention;
    const std::string p = "model.language_model.layers." + std::to_string(i);
    // Official Muse-Glimmer-1.5-30B-NVFP4 qat_quantization_spec.json / hf_quant_config.json:
    // attention projections & lm_head are W4A16_NVFP4 (BF16 activations); MLP is NVFP4 W4A4.
    if (!load_planes(idx, stg, cur, p + ".self_attn.q_proj", Q, H, L.q, err, kTypeNvfp4PlanesW4A16) ||
        !load_planes(idx, stg, cur, p + ".self_attn.k_proj", KV, H, L.k, err, kTypeNvfp4PlanesW4A16) ||
        !load_planes(idx, stg, cur, p + ".self_attn.v_proj", KV, H, L.v, err, kTypeNvfp4PlanesW4A16) ||
        !load_planes(idx, stg, cur, p + ".self_attn.o_proj", H, Q, L.o, err, kTypeNvfp4PlanesW4A16) ||
        !load_planes(idx, stg, cur, p + ".self_attn.gate_proj", Q, H, L.attn_gate, err, kTypeNvfp4PlanesW4A16) ||
        !load_planes(idx, stg, cur, p + ".mlp.gate_proj", F, H, L.gate, err, kTypeNvfp4Planes) ||
        !load_planes(idx, stg, cur, p + ".mlp.up_proj", F, H, L.up, err, kTypeNvfp4Planes) ||
        !load_planes(idx, stg, cur, p + ".mlp.down_proj", H, F, L.down, err, kTypeNvfp4Planes))
        return false;
    L.attn_norm = load_norm(idx, stg, cur, p + ".input_layernorm.weight", H, 1.0f, err);
    L.attn_post_norm = load_norm(idx, stg, cur, p + ".post_attention_layernorm.weight", H, 1.0f, err);
    L.ffn_norm = load_norm(idx, stg, cur, p + ".pre_feedforward_layernorm.weight", H, 1.0f, err);
    L.ffn_post_norm = load_norm(idx, stg, cur, p + ".post_feedforward_layernorm.weight", H, 1.0f, err);
    return L.attn_norm && L.attn_post_norm && L.ffn_norm && L.ffn_post_norm;
}

bool populate_tail(const st::ShardIndex& idx, const Stager& stg, Cursor& cur, const MuseConfig& cfg,
                   dense::Weights* w_out, std::string& err, bool host_embd = false, Cursor* embd_cur = nullptr) {
    const int64_t H = cfg.hidden, V = cfg.vocab;
    dense::Linear head;
    if (!load_planes(idx, stg, cur, "lm_head", V, H, head, err, kTypeNvfp4PlanesW4A16)) return false;

    uint8_t* edev = nullptr;
    uint8_t* esdev = nullptr;
    float* egdev = nullptr;
    if (!host_embd || embd_cur != nullptr) {
        const st::TensorEntry* ec = want(idx, "model.language_model.embed_tokens.weight", st::Dtype::U8, {V, H / 2}, err);
        const st::TensorEntry* es = want(idx, "model.language_model.embed_tokens.weight_scale", st::Dtype::F8_E4M3,
                                         {V, H / 16}, err);
        const st::TensorEntry* eg = idx.find("model.language_model.embed_tokens.weight_scale_2");
        if (ec == nullptr || es == nullptr || eg == nullptr || eg->dtype != st::Dtype::F32 ||
            !(eg->shape.empty() || (eg->shape.size() == 1 && eg->shape[0] == 1)) || eg->nbytes() != 4) {
            if (err.empty()) err = "muse_glimmer: bad embedding scales";
            return false;
        }
        Cursor& dst_cur = host_embd ? *embd_cur : cur;
        edev = static_cast<uint8_t*>(dst_cur.take((size_t) V * (size_t) (H / 2)));
        esdev = static_cast<uint8_t*>(dst_cur.take((size_t) V * (size_t) (H / 16)));
        egdev = static_cast<float*>(dst_cur.take(4));
        if (host_embd) {
            if (!stg.copy_host(idx, "model.language_model.embed_tokens.weight", edev, 0, (uint64_t) V * (H / 2), err) ||
                !stg.copy_host(idx, "model.language_model.embed_tokens.weight_scale", esdev, 0, (uint64_t) V * (H / 16), err) ||
                !stg.copy_host(idx, "model.language_model.embed_tokens.weight_scale_2", egdev, 0, 4, err))
                return false;
        } else {
            if (!stg.copy(idx, "model.language_model.embed_tokens.weight", edev, 0, (uint64_t) V * (H / 2), err) ||
                !stg.copy(idx, "model.language_model.embed_tokens.weight_scale", esdev, 0, (uint64_t) V * (H / 16), err))
                return false;
            float egs = 0.0f;
            if (!stg.copy_host(idx, "model.language_model.embed_tokens.weight_scale_2", &egs, 0, 4, err)) return false;
            if (cudaMemcpy(egdev, &egs, 4, cudaMemcpyHostToDevice) != cudaSuccess) {   // sync-ok: model load / WAKE dense reload
                err = "muse_glimmer: uploading embedding scale failed";
                return false;
            }
        }
    }

    float* qn = static_cast<float*>(cur.take((size_t) cfg.head_dim * 4));
    float* kn = static_cast<float*>(cur.take((size_t) cfg.head_dim * 4));
    std::vector<float> qv((size_t) cfg.head_dim, (float) cfg.qk_scale), kvn((size_t) cfg.head_dim, 1.0f);
    if (cudaMemcpy(qn, qv.data(), qv.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||   // sync-ok: model load / WAKE dense reload
        cudaMemcpy(kn, kvn.data(), kvn.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {   // sync-ok: model load / WAKE dense reload
        err = "muse_glimmer: uploading QK norm scales failed";
        return false;
    }

    float* en = static_cast<float*>(cur.take((size_t) H * 4));
    std::vector<float> ones((size_t) H, 1.0f);
    if (cudaMemcpy(en, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {   // sync-ok: model load / WAKE dense reload
        err = "muse_glimmer: uploading embedding norm failed";
        return false;
    }
    const float* out_norm = load_norm(idx, stg, cur, "model.language_model.norm.weight", H, 0.0f, err);
    if (!out_norm) return false;

    if (w_out != nullptr) {
        w_out->head = head;
        w_out->embedding_nvfp4.codes = edev;
        w_out->embedding_nvfp4.scales = esdev;
        w_out->embedding_nvfp4.global_scale = egdev;
        w_out->embedding_nvfp4.rows = V;
        w_out->embedding_nvfp4.cols = H;
        for (dense::Layer& L : w_out->layers) { L.q_norm = qn; L.k_norm = kn; }
        w_out->embed_norm = en;
        w_out->out_norm = out_norm;
    }
    return true;
}

bool load_dflash2_assistant(const std::string& dir, const MuseConfig& cfg, const MuseAssistantConfig& ac,
                            uint64_t dflash_est, const Stager& stg, void*& arena_out, dense::BlockDrafter& bd,
                            std::string& err) {
    if (cudaMalloc(&arena_out, dflash_est) != cudaSuccess) {
        arena_out = nullptr;
        err = "muse_glimmer assistant: out of device memory";
        return false;
    }
    Cursor dcur{static_cast<uint8_t*>(arena_out), 0};
    st::ShardIndex aidx;
    if (!aidx.open(dir, err)) {
        err = "muse_glimmer assistant: " + err;
        return false;
    }
    const int64_t H = cfg.hidden, F = cfg.intermediate;
    bd = dense::BlockDrafter{};
    bd.present = true;
    bd.block = (int) ac.block;
    bd.mask_id = (int) ac.mask_id;
    bd.conv_group = (int) ac.conv_group;
    bd.rank = (int) ac.rank;
    bd.top_k = (int) ac.top_k;
    bd.window = (int) ac.sliding_window;
    bd.n_head = (int) ac.n_head;
    bd.n_kv = (int) ac.n_kv;
    bd.head_dim = (int) ac.head_dim;
    bd.bf16_kv = true;
    bd.theta = (float) ac.theta;
    bd.eps = (float) ac.eps;
    bd.target_layers = ac.targets;
    const int64_t conv_rows = 2LL * ac.conv_kernel * (H / ac.conv_group);
    bd.layers.resize((size_t) ac.layers);
    for (int64_t i = 0; i < ac.layers; ++i) {
        dense::BlockDrafter::Layer& D = bd.layers[(size_t) i];
        const std::string p = "layers." + std::to_string(i) + ".";
        const int64_t Q = ac.n_head * ac.head_dim, KV = ac.n_kv * ac.head_dim;
        if (!load_planes(aidx, stg, dcur, p + "self_attn.q_proj", Q, H, D.q, err, kTypeNvfp4PlanesW4A16) ||
            !load_planes(aidx, stg, dcur, p + "self_attn.k_proj", KV, H, D.k, err, kTypeNvfp4PlanesW4A16) ||
            !load_planes(aidx, stg, dcur, p + "self_attn.v_proj", KV, H, D.v, err, kTypeNvfp4PlanesW4A16) ||
            !load_planes(aidx, stg, dcur, p + "self_attn.o_proj", H, Q, D.o, err, kTypeNvfp4PlanesW4A16) ||
            !load_planes(aidx, stg, dcur, p + "mlp.gate_proj", F, H, D.gate, err, kTypeNvfp4PlanesW4A16) ||
            !load_planes(aidx, stg, dcur, p + "mlp.up_proj", F, H, D.up, err, kTypeNvfp4PlanesW4A16) ||
            !load_planes(aidx, stg, dcur, p + "mlp.down_proj", H, F, D.down, err, kTypeNvfp4PlanesW4A16) ||
            !load_bf16_linear(aidx, stg, dcur, p + "attention_conv.kernel_projection.weight", conv_rows, H, D.conv_a, err) ||
            !load_bf16_linear(aidx, stg, dcur, p + "mlp_conv.kernel_projection.weight", conv_rows, H, D.conv_f, err))
            return false;
        D.attn_norm = load_norm(aidx, stg, dcur, p + "input_layernorm.weight", H, 0.0f, err);
        D.ffn_norm = load_norm(aidx, stg, dcur, p + "post_attention_layernorm.weight", H, 0.0f, err);
        D.q_norm = load_norm(aidx, stg, dcur, p + "self_attn.q_norm.weight", ac.head_dim, 0.0f, err);
        D.k_norm = load_norm(aidx, stg, dcur, p + "self_attn.k_norm.weight", ac.head_dim, 0.0f, err);
        D.base_a = load_bf16_f32(aidx, stg, dcur, p + "attention_conv.base_kernel", {2, 2, H}, err);
        D.base_f = load_bf16_f32(aidx, stg, dcur, p + "mlp_conv.base_kernel", {2, 2, H}, err);
        if (!D.attn_norm || !D.ffn_norm || !D.q_norm || !D.k_norm || !D.base_a || !D.base_f) {
            if (err.empty()) err = "muse_glimmer assistant: incomplete layer";
            return false;
        }
    }
    for (size_t j = 0; j < ac.targets.size(); ++j) {
        dense::Linear fc;
        if (!load_planes_slice(aidx, stg, dcur, "fc.weight", "fc.weight_scale", "fc.weight_scale_2", H,
                               H * (int64_t) ac.targets.size(), H * (int64_t) j, H, fc, err))
            return false;
        bd.fc.push_back(fc);
    }
    bd.hidden_norm = load_norm(aidx, stg, dcur, "hidden_norm.weight", H, 0.0f, err);
    bd.norm = load_norm(aidx, stg, dcur, "norm.weight", H, 0.0f, err);
    bd.sel_h = load_bf16_raw(aidx, stg, dcur, "candidate_selector.hidden_projection.weight", {ac.rank, H}, err);
    bd.pred = load_bf16_raw(aidx, stg, dcur, "candidate_selector.predecessor_codebook", {ac.vocab, ac.rank}, err);
    bd.succ = load_bf16_raw(aidx, stg, dcur, "candidate_selector.successor_codebook", {ac.vocab, ac.rank}, err);
    if (!bd.hidden_norm || !bd.norm || !bd.sel_h || !bd.pred || !bd.succ) {
        if (err.empty()) err = "muse_glimmer assistant: incomplete global tensors";
        return false;
    }
    moengine::log::info("moengine muse_glimmer",
                        "assistant %s: %lld layers, block %lld, mask %lld, taps [%s], rank %lld top-k %lld, %.2f GiB W4A16 NVFP4 (BF16 KV)",
                        dir.c_str(), (long long) ac.layers, (long long) ac.block, (long long) ac.mask_id,
                        [&] { std::string s; for (size_t k = 0; k < ac.targets.size(); ++k) s += (k ? "," : "") + std::to_string(ac.targets[k]); return s; }().c_str(),
                        (long long) ac.rank, (long long) ac.top_k, (double) dflash_est / 1073741824.0);
    return true;
}

}  // namespace

MuseGlimmerModel::~MuseGlimmerModel() {
    const int dev = device_;
    if (dev >= 0) {
        (void) cudaSetDevice(dev);
        (void) cudaDeviceSynchronize();  // sync-ok: model destructor drain
    }
    dense_.reset();
    if (plugin_vtable_ != nullptr && plugin_repo_ != nullptr) {
        plugin_vtable_->close(plugin_repo_);
        plugin_repo_ = nullptr;
        plugin_vtable_ = nullptr;
    }
    weight_slab_.release();
    if (host_embd_arena_ != nullptr) {
        cudaFreeHost(host_embd_arena_);
        host_embd_arena_ = nullptr;
        host_embd_bytes_ = 0;
        host_embd_ = false;
    }
    if (dflash_arena_ != nullptr) {
        if (dev >= 0) (void) cudaSetDevice(dev);
        cudaFree(dflash_arena_);
        dflash_arena_ = nullptr;
    }
}

model::Result MuseGlimmerModel::plan(const model::LoadRequest& req, core::LoadPlan&,
                                     std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (!req.source || !req.source.data) {
        return {model::Status::Error, "muse_glimmer: requires a direct .safetensors checkpoint directory"};
    }
    source_ = std::static_pointer_cast<MuseSource>(req.source.data);
    if (source_->plugin_vtable != nullptr) {
        return plan_plugin(req);
    }
    const std::string& dir = source_->dir;
    MuseConfig cfg;
    std::string err;
    if (!cfg.load(dir, err)) return {model::Status::Error, err};

    device_ = req.gpus.cards.empty() ? 0 : req.gpus.cards[0].device;
    if (cudaSetDevice(device_) != cudaSuccess) return {model::Status::Error, "muse_glimmer: cudaSetDevice failed"};
    st::ShardIndex idx;
    if (!idx.open(dir, err)) return {model::Status::Error, "muse_glimmer: " + err};
    if (req.vision || req.vision_ssd) {
        const bool external_vdir = !source_->vision_dir.empty() && source_->vision_dir != dir;
        VisionConfig vcfg = cfg.vision;
        st::ShardIndex ext_vidx;
        if (external_vdir) {
            MuseConfig ext_cfg;
            if (!ext_cfg.load(source_->vision_dir, err))
                return {model::Status::Error, "muse_glimmer vision: " + err};
            if (!ext_cfg.vision_present)
                return {model::Status::Error,
                        "muse_glimmer vision: " + source_->vision_dir + " carries no vision_config"};
            if (ext_cfg.hidden != cfg.hidden)
                return {model::Status::Error,
                        "muse_glimmer vision: hidden_size mismatch (" + std::to_string(ext_cfg.hidden) + " vs " +
                            std::to_string(cfg.hidden) + ")"};
            if (!ext_vidx.open(source_->vision_dir, err))
                return {model::Status::Error, "muse_glimmer vision: " + err};
            vcfg = ext_cfg.vision;
        } else if (!cfg.vision_present) {
            return {model::Status::Error, "muse_glimmer: --vision requested but config.json carries no vision_config"};
        }
        auto enc = std::make_shared<VisionEncoder>();
        if (!enc->stage(external_vdir ? ext_vidx : idx, vcfg, !req.vision_ssd, err))
            return {model::Status::Error, err};
        vision_ = std::move(enc);
        vision_ssd_ = req.vision_ssd;
        moengine::log::info("moengine muse_glimmer", "vision encoder: %.2f GiB staged in %s host RAM, device workspace per encode",
                            (double) vision_->weights_bytes() / 1073741824.0,
                            vision_ssd_ ? "unpinned" : "page-locked");
    } else {
        vision_.reset();
        vision_ssd_ = false;
    }

    const int64_t H = cfg.hidden, F = cfg.intermediate, V = cfg.vocab;
    const int64_t head_pad = align128(V);
    if (req.max_context <= 0)
        return {model::Status::Error, "muse_glimmer: context length was not resolved"};
    if (req.max_context > cfg.max_positions)
        return {model::Status::Error, "muse_glimmer: --max-model-len " + std::to_string(req.max_context) +
                                          " exceeds the supported maximum of " + std::to_string(cfg.max_positions) +
                                          " tokens (checkpoint context_length)"};
    max_context_ = req.max_context;

    dense::Geometry g;
    g.n_layers = (int) cfg.layers;
    g.n_embd = (int) H;
    g.n_ff = (int) F;
    g.n_vocab = (int) V;
    g.head_rows = head_pad;
    g.n_head = (int) cfg.n_head;
    g.n_kv = (int) cfg.n_kv;
    g.head_dim = (int) cfg.head_dim;
    g.rope.rot = (int) cfg.head_dim;
    g.rope.theta = (float) cfg.rope_theta;
    g.eps = (float) cfg.rms_eps;
    g.post_eps = (float) cfg.post_eps;
    g.centered_norms = true;
    g.logit_scale = (float) cfg.logit_scale;
    g.logit_softcap = (float) cfg.logit_softcap;
    g.context_length = cfg.max_positions;
    g.kinds.assign((size_t) cfg.layers, dense::Mixer::Attention);
    g.attn_window.assign((size_t) cfg.layers, 0);
    g.no_rope.assign((size_t) cfg.layers, false);
    g.kv_formats.assign((size_t) cfg.layers, 4);

    const std::string kv_opt = (req.kv.empty() || req.kv == "auto") ? std::string("bf16") : req.kv;
    const bool default_hybrid = kv_opt == "hybrid";
    int uniform_kv = -1;
    if (!default_hybrid) {
        if (kv_opt == "bf16") uniform_kv = 4;
        else if (kv_opt == "fp16" || kv_opt == "f16") uniform_kv = 0;
        else if (kv_opt == "int8") uniform_kv = 1;
        else if (kv_opt == "nvfp4") uniform_kv = 2;
        else if (kv_opt == "k8v5")
            return {model::Status::Error, "muse_glimmer: --kv-cache-dtype 'k8v5' is unsupported (use bf16, fp16, int8, nvfp4, or hybrid)"};
        else return {model::Status::Error, "muse_glimmer: unsupported --kv-cache-dtype '" + kv_opt +
                                          "' (use bf16, fp16, int8, nvfp4, or opt-in hybrid)"};
    }
    double rope_theta_seen = 0.0;
    for (int64_t i = 0; i < cfg.layers; ++i) {
        const std::string& lt = cfg.layer_types[(size_t) i];
        const bool sliding = lt == "sliding_attention";
        if (!sliding && lt != "full_attention")
            return {model::Status::Error, "muse_glimmer: unknown layer_types[" + std::to_string(i) + "] = '" + lt + "'"};
        const double theta = cfg.layer_rope_theta.empty() ? (sliding ? cfg.rope_theta : 0.0)
                                                          : cfg.layer_rope_theta[(size_t) i];
        if (theta != 0.0) {
            if (rope_theta_seen == 0.0) rope_theta_seen = theta;
            else if (std::abs(theta - rope_theta_seen) > 1e-6 * std::max(1.0, rope_theta_seen))
                return {model::Status::Error, "muse_glimmer: heterogeneous non-zero layer_rope_theta is unsupported"};
        }
        g.attn_window[(size_t) i] = sliding ? (int) cfg.sliding_window : 0;
        g.no_rope[(size_t) i] = theta == 0.0;
        g.kv_formats[(size_t) i] = (uint8_t) (uniform_kv >= 0 ? uniform_kv : (sliding ? 4 : 2));
    }
    g.rope.theta = (float) cfg.rope_theta;
    if (std::string bad = g.check(); !bad.empty()) return {model::Status::Error, "muse_glimmer: " + bad};

    cfg_ = cfg;
    const bool want_dflash = !source_->dflash2_dir.empty() && req.spec >= 2;
    MuseAssistantConfig ac;
    uint64_t dflash_est = 0;
    if (want_dflash) {
        if (!load_assistant_config(source_->dflash2_dir, cfg, ac, err)) return {model::Status::Error, err};
        dflash_est = assistant_arena_bytes(ac, cfg);
    }
    // Host-map `embed_tokens` (~756 MiB NVFP4) in pinned UVA RAM before spilling any global KV layer on tight cards
    // (Bit-exact repack: decode reads 1..16 rows/step, freeing ~756 MiB VRAM for resident global KV layers).
    host_embd_ = false;
    host_embd_bytes_ = 0;
    const uint64_t full_arena_bytes = arena_bytes_for(cfg, true);
    const uint64_t embd_bytes = embed_arena_bytes_for(cfg);
    if (req.kv_resident >= 0 && req.kv_pool) {
        size_t free_b = 0, total_b = 0;
        core::gpu_mem_info(&free_b, &total_b);
        int can_map = 0;
        (void) cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device_);
        uint64_t global_kv_bytes = 0;
        uint64_t swa_kv_bytes = 0;
        for (int64_t i = 0; i < cfg.layers; ++i) {
            const int fmt = g.kv_formats[(size_t) i];
            const uint64_t row = (uint64_t) cfg.n_kv * (uint64_t) cfg.head_dim;
            const uint64_t cell_b = (fmt == 1 || fmt == 2)
                ? (uint64_t) (kernels::kv_code_bytes(row, fmt == 2) + kernels::kv_scale_bytes(row, fmt == 2)) * 2
                : row * 4;
            if (g.attn_window[(size_t) i] > 0) {
                swa_kv_bytes += (uint64_t) std::min<int64_t>(max_context_, cfg.sliding_window + 4096) * cell_b;
            } else {
                global_kv_bytes += (uint64_t) max_context_ * cell_b;
            }
        }
        const uint64_t reserve_b = (req.vram_reserve_mib > 0 ? (uint64_t) req.vram_reserve_mib << 20 : (512ull << 20)) +
                                   (1ull << 30) + (2ull << 30);   // pool spare + decode/chunk scratch estimate
        const uint64_t want_vram = full_arena_bytes + dflash_est + swa_kv_bytes + global_kv_bytes + reserve_b;
        const uint64_t avail_ram = moengine::platform::available_memory();
        if (can_map && free_b > 0 && want_vram > free_b && (avail_ram == 0 || avail_ram > embd_bytes + (4ull << 30))) {
            void* hp = nullptr;
            void* dp = nullptr;
            if (cudaHostAlloc(&hp, embd_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp == hp) {
                host_embd_arena_ = hp;
                host_embd_bytes_ = embd_bytes;
                host_embd_ = true;
                moengine::log::info("moengine muse_glimmer",
                                    "host-mapped embed_tokens: %.0f MiB NVFP4 in pinned UVA RAM (frees VRAM for global KV)",
                                    (double) host_embd_bytes_ / 1048576.0);
            } else {
                (void) cudaGetLastError();
                if (hp) cudaFreeHost(hp);
            }
        }
    }
    const uint64_t arena_bytes = arena_bytes_for(cfg, !host_embd_);
    if (!weight_slab_.open(arena_bytes, err, device_)) {
        return {model::Status::Error, "muse_glimmer: out of device memory for the weights (" +
                                      std::to_string(arena_bytes >> 20) + " MiB): " + err};
    }
    weight_arena_bytes_ = weight_slab_.capacity();
    Cursor cur{weight_slab_.data(), 0};
    Cursor embd_cur{static_cast<uint8_t*>(host_embd_arena_), 0};
    Stager stg;
    if (!stg.init(err)) return {model::Status::Error, err};

    dense::Weights w;
    w.layers.resize((size_t) cfg.layers);
    layer_spans_.clear();
    layer_spans_.reserve((size_t) cfg.layers);
    for (int64_t i = 0; i < cfg.layers; ++i) {
        const uint64_t off0 = cur.used;
        if (!populate_layer(idx, stg, cur, cfg, i, &w.layers[(size_t) i], err))
            return {model::Status::Error, err};
        layer_spans_.emplace_back(off0, cur.used);
    }
    tail_span_begin_ = cur.used;
    if (!populate_tail(idx, stg, cur, cfg, &w, err, host_embd_, host_embd_ ? &embd_cur : nullptr))
        return {model::Status::Error, err};
    tail_span_end_ = cur.used;

    uint64_t dflash_bytes = 0;
    if (want_dflash) {
        if (!load_dflash2_assistant(source_->dflash2_dir, cfg, ac, dflash_est, stg, dflash_arena_, w.dflash, err))
            return {model::Status::Error, err};
        dflash_bytes = dflash_est;
    }

    sessions_ = std::max(1, req.sessions);
    dense::Options o;
    o.max_context = max_context_;
    o.max_context_given = req.max_context_given;
    o.auto_host_kv_offload = req.kv_resident >= 0;
    o.sessions = sessions_;
    o.spec = want_dflash ? std::clamp(req.spec, 2, 32) : 0;
    o.draft = want_dflash;
    o.drafter = want_dflash ? dense::Drafter::Block : dense::Drafter::None;
    o.vision = false;
    o.kv_pool = req.kv_pool;
    o.kv_resident = req.kv_resident > 0 ? req.kv_resident : 0;
    o.kv_budget = req.kv_budget;
    o.kv_int8 = false;
    o.kv_fp4 = false;
    o.kv_k8v5 = false;
    o.gpu_weight_bytes = arena_bytes + dflash_bytes;
    o.arch = "muse_glimmer";
    o.lora_path = source_->lora_path;
    o.lora_scale = source_->lora_scale;
    dense_ = dense::make_model(g, w, o, err);
    if (!dense_) return {model::Status::Error, err};
    if (o.kv_pool) {
        const uint64_t vision_lora_spare = (vision_ && !source_->lora_path.empty()) ? (512ull << 20) : 0;
        const uint64_t reserve =
            (req.vram_reserve_mib > 0 ? (uint64_t) req.vram_reserve_mib << 20 : 0) + vision_lora_spare;
        if (!dense::size_kv_pool(*dense_, reserve, err)) return {model::Status::Error, err};
        max_context_ = dense::model_context(*dense_);
    }

    desc_ = model::ModelDesc{};
    desc_.arch = "muse_glimmer";
    desc_.n_layers = cfg.layers;
    desc_.n_embd = H;
    desc_.n_vocab = V;
    desc_.context_length = cfg.max_positions;
    moengine::log::info("moengine muse_glimmer",
                        "%s: %lld layers, hidden %lld, FF %lld, vocab %lld, weights %.2f GiB, context %lld, kv=%s, %s",
                        dir.c_str(), (long long) cfg.layers, (long long) H, (long long) F, (long long) V,
                        (double) arena_bytes / 1073741824.0, (long long) max_context_,
                        default_hybrid ? "hybrid" : kv_opt.c_str(),
                        default_hybrid ? "BF16 local / NVFP4 global KV" : "explicit KV mode");
    return {};
}

uint64_t MuseGlimmerModel::dense_slab_bytes() const {
    return weight_slab_.using_vmm() ? weight_slab_.capacity() : 0;
}

uint64_t MuseGlimmerModel::shed_dense(uint64_t bytes, std::string& err) {
    if (!weight_slab_.using_vmm()) {
        err = "muse_glimmer: weight slab is not VMM-backed";
        return 0;
    }
    const core::OnDevice on(device_);
    (void) cudaDeviceSynchronize();  // sync-ok: VMM weight slab shed barrier
    return weight_slab_.shed(bytes, err);
}

bool MuseGlimmerModel::reload_slab_range(uint64_t from_off, uint64_t to_off, std::string& err) {
    if (plugin_vtable_ != nullptr && plugin_repo_ != nullptr) {
        return reload_plugin_slab_range(from_off, to_off, err);
    }
    if (!source_ || source_->dir.empty()) {
        err = "muse_glimmer: missing checkpoint source for dense slab reload";
        return false;
    }
    st::ShardIndex idx;
    if (!idx.open(source_->dir, err)) return false;
    Stager stg;
    if (!stg.init(err)) return false;
    uint8_t* const base = weight_slab_.data();
    for (size_t i = 0; i < layer_spans_.size(); ++i) {
        const auto [s0, s1] = layer_spans_[i];
        if (s1 <= from_off || s0 >= to_off) continue;
        Cursor cur{base, s0};
        if (!populate_layer(idx, stg, cur, cfg_, (int64_t) i, nullptr, err)) return false;
    }
    if (tail_span_end_ > from_off && tail_span_begin_ < to_off) {
        Cursor cur{base, tail_span_begin_};
        if (!populate_tail(idx, stg, cur, cfg_, nullptr, err, host_embd_, nullptr)) return false;
    }
    return true;
}

namespace {

int map_plugin_engine_fmt(uint32_t fmt) {
    switch (fmt) {
    case ENGINE_FMT_BF16: return kTypeBf16;
    case ENGINE_FMT_F8_E4M3: return 44;
    case ENGINE_FMT_NVFP4_PLANES: return kTypeNvfp4Planes;
    case ENGINE_FMT_OPAQUE: return 0;
    default: return 0;
    }
}

bool resolve_plugin_tensor(const FormatPluginVTable* vt, PluginRepoHandle repo, const std::string& hf_name,
                           const std::string& gguf_name, std::string& out_name, WeightSlabDesc& out_desc,
                           std::string& err) {
    if (!hf_name.empty() && vt->describe_tensor(repo, hf_name.c_str(), &out_desc) == 0) {
        out_name = hf_name;
        return true;
    }
    if (!gguf_name.empty() && vt->describe_tensor(repo, gguf_name.c_str(), &out_desc) == 0) {
        out_name = gguf_name;
        return true;
    }
    err = "muse_glimmer plugin: missing tensor '" + hf_name + "' (alt '" + gguf_name + "')";
    return false;
}

bool read_plugin_norm_f32(const FormatPluginVTable* vt, PluginRepoHandle repo, const std::string& name,
                          const WeightSlabDesc& desc, int64_t n, float add, std::vector<float>& out,
                          std::string& err) {
    out.assign((size_t) n, 0.0f);
    std::vector<uint8_t> raw((size_t) desc.byte_size);
    char eb[256] = {};
    if (vt->read_tensor(repo, name.c_str(), raw.data(), raw.size(), eb, sizeof(eb)) != 0) {
        err = eb[0] != '\0' ? std::string(eb) : ("muse_glimmer plugin: read_tensor failed for " + name);
        return false;
    }
    if (desc.engine_fmt == ENGINE_FMT_F32 && desc.byte_size == (uint64_t) n * 4u) {
        std::memcpy(out.data(), raw.data(), (size_t) n * 4u);
    } else if (desc.engine_fmt == ENGINE_FMT_BF16 && desc.byte_size == (uint64_t) n * 2u) {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw.data() + (size_t) i * 2u, 2);
            const uint32_t u = (uint32_t) b << 16;
            std::memcpy(&out[(size_t) i], &u, 4);
        }
    } else if (desc.byte_size == (uint64_t) n * 4u) {
        std::memcpy(out.data(), raw.data(), (size_t) n * 4u);
    } else {
        err = "muse_glimmer plugin: unsupported norm format/size for " + name;
        return false;
    }
    if (add != 0.0f) {
        for (float& v : out) v += add;
    }
    return true;
}

}  // namespace

bool MuseGlimmerModel::reload_plugin_slab_range(uint64_t from_off, uint64_t to_off, std::string& err) {
    if (plugin_vtable_ == nullptr || plugin_repo_ == nullptr) {
        err = "muse_glimmer plugin: missing open plugin repo for dense slab reload";
        return false;
    }
    uint8_t* const base = weight_slab_.data();
    std::vector<uint8_t> host_buf;
    for (const PluginSlabSpan& sp : plugin_spans_) {
        const uint64_t end_off = sp.off + sp.bytes + sp.guard;
        if (end_off <= from_off || sp.off >= to_off) continue;
        if (sp.is_norm) {
            WeightSlabDesc d{};
            if (plugin_vtable_->describe_tensor(plugin_repo_, sp.name.c_str(), &d) != 0) {
                err = "muse_glimmer plugin reload: describe_tensor failed for " + sp.name;
                return false;
            }
            std::vector<float> norm_f32;
            if (!read_plugin_norm_f32(plugin_vtable_, plugin_repo_, sp.name, d, (int64_t) (sp.bytes / 4u), sp.norm_add,
                                      norm_f32, err))
                return false;
            if (cudaMemcpy(base + sp.off, norm_f32.data(), sp.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {   // sync-ok: WAKE dense reload
                err = "muse_glimmer plugin reload: norm upload failed for " + sp.name;
                return false;
            }
        } else {
            host_buf.resize((size_t) sp.bytes);
            char eb[256] = {};
            if (plugin_vtable_->read_tensor(plugin_repo_, sp.name.c_str(), host_buf.data(), host_buf.size(), eb,
                                            sizeof(eb)) != 0) {
                err = eb[0] != '\0' ? std::string(eb) : ("muse_glimmer plugin reload: read_tensor failed for " + sp.name);
                return false;
            }
            if (cudaMemcpy(base + sp.off, host_buf.data(), sp.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {   // sync-ok: WAKE dense reload
                err = "muse_glimmer plugin reload: upload failed for " + sp.name;
                return false;
            }
            if (sp.guard > 0 && cudaMemset(base + sp.off + sp.bytes, 0, sp.guard) != cudaSuccess) {
                err = "muse_glimmer plugin reload: guard zero failed for " + sp.name;
                return false;
            }
        }
    }
    return true;
}

model::Result MuseGlimmerModel::plan_plugin(const model::LoadRequest& req) {
    const FormatPluginVTable* vt = source_->plugin_vtable;
    std::string err;
    char eb[256] = {};
    PluginRepoHandle repo = nullptr;
    if (vt->open(source_->plugin_path.c_str(), "", &repo, eb, sizeof(eb)) != 0 || repo == nullptr) {
        return {model::Status::Error, eb[0] != '\0' ? std::string(eb) : "muse_glimmer plugin: open failed"};
    }
    plugin_vtable_ = vt;
    plugin_repo_ = repo;

    MuseConfig cfg;
    bool cfg_ok = false;
    if (!source_->config_json.empty()) {
        cfg_ok = load_config_json(source_->config_json, cfg, err);
    } else if (!source_->base_dir.empty()) {
        cfg_ok = cfg.load(source_->base_dir, err);
    } else {
        err = "muse_glimmer plugin: missing config_json and base_dir";
    }
    if (!cfg_ok) return {model::Status::Error, err};

    plugin_norms_centered_ = true;
    {
        std::string nc, merr;
        if (plugins::read_plugin_metadata(vt, repo, "moengine.norms_centered", nc, merr)) {
            if (nc == "0" || nc == "false") plugin_norms_centered_ = false;
        }
    }

    device_ = req.gpus.cards.empty() ? 0 : req.gpus.cards[0].device;
    if (cudaSetDevice(device_) != cudaSuccess) return {model::Status::Error, "muse_glimmer: cudaSetDevice failed"};

    if (req.vision || req.vision_ssd) {
        const std::string vdir = !source_->vision_dir.empty() ? source_->vision_dir : source_->base_dir;
        if (vdir.empty()) {
            return {model::Status::Error,
                    "muse_glimmer: --vision on this plugin checkpoint requires --vision-dir DIR"};
        }
        VisionConfig vcfg = cfg.vision;
        bool has_vision_cfg = cfg.vision_present;
        if (!source_->vision_dir.empty() || !has_vision_cfg) {
            MuseConfig ext_cfg;
            if (!ext_cfg.load(vdir, err)) {
                return {model::Status::Error, "muse_glimmer vision: " + err};
            }
            if (!ext_cfg.vision_present) {
                return {model::Status::Error,
                        "muse_glimmer vision: " + vdir + " carries no vision_config"};
            }
            if (ext_cfg.hidden != cfg.hidden) {
                return {model::Status::Error,
                        "muse_glimmer vision: hidden_size mismatch (" + std::to_string(ext_cfg.hidden) + " vs " +
                            std::to_string(cfg.hidden) + ")"};
            }
            vcfg = ext_cfg.vision;
            has_vision_cfg = true;
        }
        if (!has_vision_cfg) {
            return {model::Status::Error,
                    "muse_glimmer: --vision requested but config.json carries no vision_config"};
        }
        st::ShardIndex vidx;
        if (!vidx.open(vdir, err)) return {model::Status::Error, "muse_glimmer vision: " + err};
        auto enc = std::make_shared<VisionEncoder>();
        if (!enc->stage(vidx, vcfg, !req.vision_ssd, err)) return {model::Status::Error, err};
        vision_ = std::move(enc);
        vision_ssd_ = req.vision_ssd;
        moengine::log::info("moengine muse_glimmer",
                            "vision encoder (%s): %.2f GiB staged in %s host RAM, device workspace per encode",
                            vdir.c_str(), (double) vision_->weights_bytes() / 1073741824.0,
                            vision_ssd_ ? "unpinned" : "page-locked");
    } else {
        vision_.reset();
        vision_ssd_ = false;
    }

    const int64_t H = cfg.hidden, F = cfg.intermediate, V = cfg.vocab;
    const int64_t Q = cfg.n_head * cfg.head_dim, KV = cfg.n_kv * cfg.head_dim;
    if (req.max_context <= 0) return {model::Status::Error, "muse_glimmer: context length was not resolved"};
    if (req.max_context > cfg.max_positions) {
        return {model::Status::Error, "muse_glimmer: --max-model-len exceeds checkpoint context_length"};
    }
    max_context_ = req.max_context;

    dense::Geometry g;
    g.n_layers = (int) cfg.layers;
    g.n_embd = (int) H;
    g.n_ff = (int) F;
    g.n_vocab = (int) V;
    g.head_rows = V;
    g.n_head = (int) cfg.n_head;
    g.n_kv = (int) cfg.n_kv;
    g.head_dim = (int) cfg.head_dim;
    g.rope.rot = (int) cfg.head_dim;
    g.rope.theta = (float) cfg.rope_theta;
    g.eps = (float) cfg.rms_eps;
    g.post_eps = (float) cfg.post_eps;
    g.centered_norms = plugin_norms_centered_;
    g.logit_scale = (float) cfg.logit_scale;
    g.logit_softcap = (float) cfg.logit_softcap;
    g.context_length = cfg.max_positions;
    g.kinds.assign((size_t) cfg.layers, dense::Mixer::Attention);
    g.attn_window.assign((size_t) cfg.layers, 0);
    g.no_rope.assign((size_t) cfg.layers, false);
    g.kv_formats.assign((size_t) cfg.layers, 4);

    const std::string kv_opt = (req.kv.empty() || req.kv == "auto") ? std::string("bf16") : req.kv;
    const bool default_hybrid = kv_opt == "hybrid";
    int uniform_kv = -1;
    if (!default_hybrid) {
        if (kv_opt == "bf16") uniform_kv = 4;
        else if (kv_opt == "fp16" || kv_opt == "f16") uniform_kv = 0;
        else if (kv_opt == "int8") uniform_kv = 1;
        else if (kv_opt == "nvfp4") uniform_kv = 2;
        else if (kv_opt == "k8v5")
            return {model::Status::Error, "muse_glimmer: --kv-cache-dtype 'k8v5' is unsupported (use bf16, fp16, int8, nvfp4, or hybrid)"};
        else return {model::Status::Error, "muse_glimmer: unsupported --kv-cache-dtype '" + kv_opt + "'"};
    }
    double rope_theta_seen = 0.0;
    for (int64_t i = 0; i < cfg.layers; ++i) {
        const std::string& lt = cfg.layer_types[(size_t) i];
        const bool sliding = lt == "sliding_attention";
        const double theta = cfg.layer_rope_theta.empty() ? (sliding ? cfg.rope_theta : 0.0)
                                                          : cfg.layer_rope_theta[(size_t) i];
        if (theta != 0.0) {
            if (rope_theta_seen == 0.0) rope_theta_seen = theta;
            else if (std::abs(theta - rope_theta_seen) > 1e-6 * std::max(1.0, rope_theta_seen))
                return {model::Status::Error, "muse_glimmer: heterogeneous non-zero layer_rope_theta is unsupported"};
        }
        g.attn_window[(size_t) i] = sliding ? (int) cfg.sliding_window : 0;
        g.no_rope[(size_t) i] = theta == 0.0;
        g.kv_formats[(size_t) i] = (uint8_t) (uniform_kv >= 0 ? uniform_kv : (sliding ? 4 : 2));
    }
    if (std::string bad = g.check(); !bad.empty()) return {model::Status::Error, "muse_glimmer: " + bad};
    cfg_ = cfg;

    struct MatPlan {
        std::string name;
        WeightSlabDesc desc{};
        int64_t rows = 0;
        int64_t cols = 0;
    };
    struct LayerPlan {
        MatPlan q, k, v, o, attn_gate, gate, up, down;
        std::string attn_norm, attn_post_norm, ffn_norm, ffn_post_norm;
        WeightSlabDesc attn_norm_d{}, attn_post_norm_d{}, ffn_norm_d{}, ffn_post_norm_d{};
        std::string q_norm, k_norm;
        WeightSlabDesc q_norm_d{}, k_norm_d{};
        bool has_q_norm = false, has_k_norm = false;
    };
    std::vector<LayerPlan> lplans((size_t) cfg.layers);
    for (int64_t i = 0; i < cfg.layers; ++i) {
        LayerPlan& lp = lplans[(size_t) i];
        const std::string hp = "model.language_model.layers." + std::to_string(i);
        const std::string gp = "blk." + std::to_string(i);
        auto res_mat = [&](MatPlan& mp, const std::string& hn, const std::string& gn, int64_t r, int64_t c) -> bool {
            mp.rows = r;
            mp.cols = c;
            return resolve_plugin_tensor(vt, repo, hn, gn, mp.name, mp.desc, err);
        };
        if (!res_mat(lp.q, hp + ".self_attn.q_proj.weight", gp + ".attn_q.weight", Q, H) ||
            !res_mat(lp.k, hp + ".self_attn.k_proj.weight", gp + ".attn_k.weight", KV, H) ||
            !res_mat(lp.v, hp + ".self_attn.v_proj.weight", gp + ".attn_v.weight", KV, H) ||
            !res_mat(lp.o, hp + ".self_attn.o_proj.weight", gp + ".attn_output.weight", H, Q) ||
            !res_mat(lp.attn_gate, hp + ".self_attn.gate_proj.weight", gp + ".attn_gate.weight", Q, H) ||
            !res_mat(lp.gate, hp + ".mlp.gate_proj.weight", gp + ".ffn_gate.weight", F, H) ||
            !res_mat(lp.up, hp + ".mlp.up_proj.weight", gp + ".ffn_up.weight", F, H) ||
            !res_mat(lp.down, hp + ".mlp.down_proj.weight", gp + ".ffn_down.weight", H, F))
            return {model::Status::Error, err};
        if (!resolve_plugin_tensor(vt, repo, hp + ".input_layernorm.weight", gp + ".attn_norm.weight", lp.attn_norm,
                                   lp.attn_norm_d, err) ||
            !resolve_plugin_tensor(vt, repo, hp + ".post_attention_layernorm.weight", gp + ".post_attention_norm.weight",
                                   lp.attn_post_norm, lp.attn_post_norm_d, err) ||
            !resolve_plugin_tensor(vt, repo, hp + ".pre_feedforward_layernorm.weight", gp + ".ffn_norm.weight",
                                   lp.ffn_norm, lp.ffn_norm_d, err) ||
            !resolve_plugin_tensor(vt, repo, hp + ".post_feedforward_layernorm.weight", gp + ".post_ffw_norm.weight",
                                   lp.ffn_post_norm, lp.ffn_post_norm_d, err))
            return {model::Status::Error, err};
        std::string ignore_err;
        lp.has_q_norm = resolve_plugin_tensor(vt, repo, hp + ".self_attn.q_norm.weight", gp + ".attn_q_norm.weight",
                                              lp.q_norm, lp.q_norm_d, ignore_err);
        lp.has_k_norm = resolve_plugin_tensor(vt, repo, hp + ".self_attn.k_norm.weight", gp + ".attn_k_norm.weight",
                                              lp.k_norm, lp.k_norm_d, ignore_err);
    }

    MatPlan head_plan;
    head_plan.rows = V;
    head_plan.cols = H;
    if (!resolve_plugin_tensor(vt, repo, "lm_head.weight", "output.weight", head_plan.name, head_plan.desc, err))
        return {model::Status::Error, err};

    std::string embd_name, out_norm_name;
    WeightSlabDesc embd_desc{}, out_norm_desc{};
    if (!resolve_plugin_tensor(vt, repo, "model.language_model.embed_tokens.weight", "token_embd.weight", embd_name,
                               embd_desc, err) ||
        !resolve_plugin_tensor(vt, repo, "model.language_model.norm.weight", "output_norm.weight", out_norm_name,
                               out_norm_desc, err))
        return {model::Status::Error, err};

    auto slab_need = [](const WeightSlabDesc& d) -> uint64_t {
        const uint64_t al = std::max<uint64_t>(256u, d.alignment);
        return align_up(d.byte_size + d.guard_bytes, al) + al;
    };
    uint64_t gpu_est = 0;
    for (const LayerPlan& lp : lplans) {
        for (const MatPlan* mp : {&lp.q, &lp.k, &lp.v, &lp.o, &lp.attn_gate, &lp.gate, &lp.up, &lp.down})
            gpu_est += slab_need(mp->desc);
        gpu_est += 4u * (align_up((uint64_t) H * 4u, 256u) + 256u);
        if (lp.has_q_norm) gpu_est += align_up((uint64_t) cfg.head_dim * 4u, 256u) + 256u;
        if (lp.has_k_norm) gpu_est += align_up((uint64_t) cfg.head_dim * 4u, 256u) + 256u;
    }
    gpu_est += slab_need(head_plan.desc);
    gpu_est += align_up((uint64_t) H * 4u, 256u) * 2u + align_up((uint64_t) cfg.head_dim * 4u, 256u) * 2u + 4096u;
    const uint64_t embd_bytes = align_up(embd_desc.byte_size + embd_desc.guard_bytes, 4096u);

    const bool want_dflash = !source_->dflash2_dir.empty() && req.spec >= 2;
    MuseAssistantConfig ac;
    uint64_t dflash_est = 0;
    if (want_dflash) {
        if (!load_assistant_config(source_->dflash2_dir, cfg, ac, err)) return {model::Status::Error, err};
        dflash_est = assistant_arena_bytes(ac, cfg);
    }

    host_embd_ = false;
    host_embd_bytes_ = 0;
    if (req.kv_resident >= 0) {
        size_t free_b = 0, total_b = 0;
        core::gpu_mem_info(&free_b, &total_b);
        int can_map = 0;
        (void) cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device_);
        // Include decode/prefill scratch + KV pool headroom (~4.5 GiB) + optional LoRA & DFlash2 so large GGUF/EXL3
        // checkpoints cleanly host-map token_embd into pinned UVA RAM on 24 GiB cards before starving the KV pool.
        size_t lora_est = 0;
        if (!source_->lora_path.empty()) {
            std::string lerr;
            if (!dense::LoraOverlay::estimate_vram_bytes(source_->lora_path, lora_est, lerr)) {
                return {model::Status::Error, "muse_glimmer: LoRA estimate failed: " + lerr};
            }
        }
        const uint64_t reserve_b = (req.vram_reserve_mib > 0 ? (uint64_t) req.vram_reserve_mib << 20 : (512ull << 20)) +
                                   (4ull << 30) + lora_est + dflash_est;
        const uint64_t avail_ram = moengine::platform::available_memory();
        if (can_map && free_b > 0 && gpu_est + embd_bytes + reserve_b > free_b &&
            (avail_ram == 0 || avail_ram > embd_bytes + (4ull << 30))) {
            void* hp = nullptr;
            void* dp = nullptr;
            if (cudaHostAlloc(&hp, embd_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess && dp == hp) {
                host_embd_arena_ = hp;
                host_embd_bytes_ = embd_bytes;
                host_embd_ = true;
                moengine::log::info("moengine muse_glimmer",
                                    "plugin host-mapped token_embd: %.0f MiB in pinned UVA RAM",
                                    (double) host_embd_bytes_ / 1048576.0);
            } else {
                (void) cudaGetLastError();
                if (hp) cudaFreeHost(hp);
            }
        }
    }

    const uint64_t arena_bytes = gpu_est + (host_embd_ ? 0u : slab_need(embd_desc));
    if (!weight_slab_.open(arena_bytes, err, device_)) {
        return {model::Status::Error, "muse_glimmer plugin: out of device memory (" +
                                      std::to_string(arena_bytes >> 20) + " MiB): " + err};
    }
    weight_arena_bytes_ = weight_slab_.capacity();
    Cursor cur{weight_slab_.data(), 0};
    plugin_spans_.clear();

    std::vector<uint8_t> stage_buf;
    auto upload_mat = [&](const MatPlan& mp, dense::Linear& out) -> bool {
        const uint64_t al = std::max<uint64_t>(256u, mp.desc.alignment);
        cur.used = align_up(cur.used, al);
        const uint64_t off = cur.used;
        void* dev_ptr = weight_slab_.data() + off;
        cur.used = off + mp.desc.byte_size + mp.desc.guard_bytes;
        stage_buf.resize((size_t) mp.desc.byte_size);
        char read_err[256] = {};
        if (vt->read_tensor(repo, mp.name.c_str(), stage_buf.data(), stage_buf.size(), read_err, sizeof(read_err)) != 0) {
            err = read_err[0] != '\0' ? std::string(read_err) : ("muse_glimmer plugin: read_tensor failed for " + mp.name);
            return false;
        }
        if (cudaMemcpy(dev_ptr, stage_buf.data(), mp.desc.byte_size, cudaMemcpyHostToDevice) != cudaSuccess) {   // sync-ok: model load
            err = "muse_glimmer plugin: cudaMemcpy failed for " + mp.name;
            return false;
        }
        if (mp.desc.guard_bytes > 0 && cudaMemset((uint8_t*) dev_ptr + mp.desc.byte_size, 0, mp.desc.guard_bytes) != cudaSuccess) {
            err = "muse_glimmer plugin: guard memset failed for " + mp.name;
            return false;
        }
        out = dense::Linear{};
        out.type = map_plugin_engine_fmt(mp.desc.engine_fmt);
        out.w = dev_ptr;
        out.rows = mp.rows;
        out.cols = mp.cols;
        if (out.type == 0) {
            if (!plugins::bind_plugin_tensor(vt, repo, mp.name.c_str(), dev_ptr, mp.rows, mp.cols, err)) return false;
        }
        plugin_spans_.push_back(PluginSlabSpan{
            .off = off,
            .bytes = mp.desc.byte_size,
            .guard = mp.desc.guard_bytes,
            .name = mp.name,
            .is_norm = false,
            .norm_add = 0.0f,
            .engine_fmt = mp.desc.engine_fmt,
        });
        return true;
    };

    auto upload_norm = [&](const std::string& name, const WeightSlabDesc& desc, int64_t n, float add,
                           const float*& out_ptr) -> bool {
        cur.used = align_up(cur.used, 256u);
        const uint64_t off = cur.used;
        float* dev_ptr = reinterpret_cast<float*>(weight_slab_.data() + off);
        cur.used = off + (uint64_t) n * 4u;
        std::vector<float> vals;
        if (!read_plugin_norm_f32(vt, repo, name, desc, n, add, vals, err)) return false;
        if (cudaMemcpy(dev_ptr, vals.data(), (size_t) n * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {   // sync-ok: model load
            err = "muse_glimmer plugin: norm upload failed for " + name;
            return false;
        }
        out_ptr = dev_ptr;
        plugin_spans_.push_back(PluginSlabSpan{
            .off = off,
            .bytes = (uint64_t) n * 4u,
            .guard = 0,
            .name = name,
            .is_norm = true,
            .norm_add = add,
            .engine_fmt = ENGINE_FMT_F32,
        });
        return true;
    };

    const float layer_norm_add = plugin_norms_centered_ ? 1.0f : 0.0f;
    dense::Weights w;
    w.layers.resize((size_t) cfg.layers);
    layer_spans_.clear();
    layer_spans_.reserve((size_t) cfg.layers);
    for (int64_t i = 0; i < cfg.layers; ++i) {
        const uint64_t off0 = cur.used;
        const LayerPlan& lp = lplans[(size_t) i];
        dense::Layer& L = w.layers[(size_t) i];
        L.kind = dense::Mixer::Attention;
        if (!upload_mat(lp.q, L.q) || !upload_mat(lp.k, L.k) || !upload_mat(lp.v, L.v) || !upload_mat(lp.o, L.o) ||
            !upload_mat(lp.attn_gate, L.attn_gate) || !upload_mat(lp.gate, L.gate) || !upload_mat(lp.up, L.up) ||
            !upload_mat(lp.down, L.down))
            return {model::Status::Error, err};
        if (!upload_norm(lp.attn_norm, lp.attn_norm_d, H, layer_norm_add, L.attn_norm) ||
            !upload_norm(lp.attn_post_norm, lp.attn_post_norm_d, H, layer_norm_add, L.attn_post_norm) ||
            !upload_norm(lp.ffn_norm, lp.ffn_norm_d, H, layer_norm_add, L.ffn_norm) ||
            !upload_norm(lp.ffn_post_norm, lp.ffn_post_norm_d, H, layer_norm_add, L.ffn_post_norm))
            return {model::Status::Error, err};
        if (lp.has_q_norm && !upload_norm(lp.q_norm, lp.q_norm_d, cfg.head_dim, 0.0f, L.q_norm))
            return {model::Status::Error, err};
        if (lp.has_k_norm && !upload_norm(lp.k_norm, lp.k_norm_d, cfg.head_dim, 0.0f, L.k_norm))
            return {model::Status::Error, err};
        layer_spans_.emplace_back(off0, cur.used);
    }

    tail_span_begin_ = cur.used;
    if (!upload_mat(head_plan, w.head)) return {model::Status::Error, err};
    if (!upload_norm(out_norm_name, out_norm_desc, H, 0.0f, w.out_norm)) return {model::Status::Error, err};

    float* default_qn = static_cast<float*>(cur.take((size_t) cfg.head_dim * 4u));
    float* default_kn = static_cast<float*>(cur.take((size_t) cfg.head_dim * 4u));
    std::vector<float> qv((size_t) cfg.head_dim, (float) cfg.qk_scale), kv_ones((size_t) cfg.head_dim, 1.0f);
    if (cudaMemcpy(default_qn, qv.data(), qv.size() * 4u, cudaMemcpyHostToDevice) != cudaSuccess ||   // sync-ok: model load
        cudaMemcpy(default_kn, kv_ones.data(), kv_ones.size() * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {   // sync-ok: model load
        return {model::Status::Error, "muse_glimmer plugin: uploading default QK norms failed"};
    }
    for (dense::Layer& L : w.layers) {
        if (!L.q_norm) L.q_norm = default_qn;
        if (!L.k_norm) L.k_norm = default_kn;
    }

    float* en = static_cast<float*>(cur.take((size_t) H * 4u));
    std::vector<float> ones((size_t) H, 1.0f);
    if (cudaMemcpy(en, ones.data(), ones.size() * 4u, cudaMemcpyHostToDevice) != cudaSuccess) {   // sync-ok: model load
        return {model::Status::Error, "muse_glimmer plugin: uploading embedding norm failed"};
    }
    w.embed_norm = en;

    if (embd_desc.engine_fmt == ENGINE_FMT_Q8_0) {
        return {model::Status::Error, "muse_glimmer plugin: legacy ENGINE_FMT_Q8_0 embeddings are not supported"};
    }
    w.embd_type = map_plugin_engine_fmt(embd_desc.engine_fmt);
    if (w.embd_type == 0) w.embd_type = kTypeBf16;
    w.embd_row_bytes = (size_t) (embd_desc.byte_size / (uint64_t) V);
    if (host_embd_) {
        char read_err[256] = {};
        if (vt->read_tensor(repo, embd_name.c_str(), host_embd_arena_, (size_t) embd_desc.byte_size, read_err,
                            sizeof(read_err)) != 0) {
            return {model::Status::Error,
                    read_err[0] != '\0' ? std::string(read_err) : "muse_glimmer plugin: read_tensor failed for token_embd"};
        }
        w.embd = reinterpret_cast<const uint16_t*>(host_embd_arena_);
    } else {
        const uint64_t al = std::max<uint64_t>(256u, embd_desc.alignment);
        cur.used = align_up(cur.used, al);
        const uint64_t off = cur.used;
        void* dev_ptr = weight_slab_.data() + off;
        cur.used = off + embd_desc.byte_size + embd_desc.guard_bytes;
        stage_buf.resize((size_t) embd_desc.byte_size);
        char read_err[256] = {};
        if (vt->read_tensor(repo, embd_name.c_str(), stage_buf.data(), stage_buf.size(), read_err, sizeof(read_err)) != 0) {
            return {model::Status::Error,
                    read_err[0] != '\0' ? std::string(read_err) : "muse_glimmer plugin: read_tensor failed for token_embd"};
        }
        if (cudaMemcpy(dev_ptr, stage_buf.data(), embd_desc.byte_size, cudaMemcpyHostToDevice) != cudaSuccess) {   // sync-ok: model load
            return {model::Status::Error, "muse_glimmer plugin: token_embd upload failed"};
        }
        w.embd = reinterpret_cast<const uint16_t*>(dev_ptr);
        plugin_spans_.push_back(PluginSlabSpan{
            .off = off,
            .bytes = embd_desc.byte_size,
            .guard = embd_desc.guard_bytes,
            .name = embd_name,
            .is_norm = false,
            .norm_add = 0.0f,
            .engine_fmt = embd_desc.engine_fmt,
        });
    }
    tail_span_end_ = cur.used;
    stage_buf.clear();
    stage_buf.shrink_to_fit();

    uint64_t dflash_bytes = 0;
    if (want_dflash) {
        Stager stg;
        if (!stg.init(err)) return {model::Status::Error, err};
        if (!load_dflash2_assistant(source_->dflash2_dir, cfg, ac, dflash_est, stg, dflash_arena_, w.dflash, err))
            return {model::Status::Error, err};
        dflash_bytes = dflash_est;
    }

    sessions_ = std::max(1, req.sessions);
    dense::Options o;
    o.max_context = max_context_;
    o.max_context_given = req.max_context_given;
    o.auto_host_kv_offload = req.kv_resident >= 0;
    o.sessions = sessions_;
    o.spec = want_dflash ? std::clamp(req.spec, 2, 32) : 0;
    o.draft = want_dflash;
    o.drafter = want_dflash ? dense::Drafter::Block : dense::Drafter::None;
    o.vision = false;
    o.kv_pool = req.kv_pool;
    o.kv_resident = req.kv_resident > 0 ? req.kv_resident : 0;
    o.kv_budget = req.kv_budget;
    o.host_embedding_bytes = host_embd_bytes_;
    o.gpu_weight_bytes = cur.used + dflash_bytes;
    o.arch = "muse_glimmer";
    o.plugin_vtable = plugin_vtable_;
    o.plugin_repo = plugin_repo_;
    o.lora_path = source_->lora_path;
    o.lora_scale = source_->lora_scale;
    dense_ = dense::make_model(g, w, o, err);
    if (!dense_) return {model::Status::Error, err};
    if (o.kv_pool) {
        const uint64_t vision_lora_spare = (vision_ && !source_->lora_path.empty()) ? (512ull << 20) : 0;
        const uint64_t reserve =
            (req.vram_reserve_mib > 0 ? (uint64_t) req.vram_reserve_mib << 20 : 0) + vision_lora_spare;
        if (!dense::size_kv_pool(*dense_, reserve, err)) return {model::Status::Error, err};
        max_context_ = dense::model_context(*dense_);
    }

    desc_ = model::ModelDesc{};
    desc_.arch = "muse_glimmer";
    desc_.n_layers = cfg.layers;
    desc_.n_embd = H;
    desc_.n_vocab = V;
    desc_.context_length = cfg.max_positions;
    moengine::log::info("moengine muse_glimmer",
                        "plugin '%s' %s: %lld layers, hidden %lld, FF %lld, vocab %lld, weights %.2f GiB, context %lld, kv=%s",
                        vt->name ? vt->name : "unknown", source_->plugin_path.c_str(), (long long) cfg.layers,
                        (long long) H, (long long) F, (long long) V, (double) cur.used / 1073741824.0,
                        (long long) max_context_, default_hybrid ? "hybrid" : kv_opt.c_str());
    return {};
}

uint64_t MuseGlimmerModel::map_dense(uint64_t bytes, std::string& err) {
    if (!weight_slab_.using_vmm()) {
        err = "muse_glimmer: weight slab is not VMM-backed";
        return 0;
    }
    const core::OnDevice on(device_);
    const uint64_t before = weight_slab_.mapped_bytes();
    const uint64_t moved = weight_slab_.map(bytes, err);
    if (moved == 0) return 0;
    if (!reload_slab_range(before, before + moved, err)) {
        std::string rerr;
        const uint64_t back = weight_slab_.shed(moved, rerr);
        if (back != moved) err += "; rollback failed (" + rerr + ")";
        return 0;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {   // sync-ok: WAKE / RECLAIM_VRAM weight reload between requests
        err = std::string("muse_glimmer dense reload: ") + cudaGetErrorString(cudaGetLastError());
        std::string rerr;
        (void) weight_slab_.shed(moved, rerr);
        return 0;
    }
    return moved;
}

model::Result MuseGlimmerModel::sleep_dense_ram(bool low, int64_t ram_keep_mib) {
    if (!weight_slab_.using_vmm()) return {};
    std::string err;
    if (low) {
        if (ram_keep_mib < 0) return {};
        const uint64_t mapped = weight_slab_.mapped_bytes();
        const uint64_t keep_bytes = (uint64_t) ram_keep_mib << 20;
        if (mapped <= keep_bytes) return {};
        const uint64_t want = std::min<uint64_t>(mapped, core::ResidencyLadder::granule_up(mapped - keep_bytes));
        const uint64_t shed = shed_dense(want, err);
        if (shed == 0 && !err.empty()) return {model::Status::Error, err};
        if (shed > 0) {
            moengine::log::info("moengine muse_glimmer",
                                "sleep: shed %.2f GiB dense weights via VMM (%.2f GiB remaining in VRAM for checkpoint, zero SSD writes)",
                                (double) shed / 1073741824.0, (double) weight_slab_.mapped_bytes() / 1073741824.0);
        }
        return {};
    }
    const uint64_t missing = weight_slab_.shed_bytes();
    if (missing == 0) return {};
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t mapped = map_dense(missing, err);
    if (mapped < missing) {
        return {model::Status::Error, err.empty() ? "muse_glimmer wake: failed to restore shed dense weights" : err};
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    moengine::log::info("moengine muse_glimmer",
                        "wake: restored %.2f GiB dense weights from read-only .safetensors in %.0f ms",
                        (double) mapped / 1073741824.0, ms);
    return {};
}

namespace {

/// Thin session decorator: inherits every text-engine hook (batched decode, paged RAM KV, logprobs, telemetry, etc.)
/// from model::ForwardingSession and adds Muse Glimmer's dynamic vision and dense VMM weight-shedding hooks.
class MuseSession final : public model::ForwardingSession {
public:
    MuseSession(MuseGlimmerModel* owner, std::unique_ptr<model::ModelSession> inner,
                std::shared_ptr<VisionEncoder> enc, bool vision_ssd)
        : ForwardingSession(std::move(inner)), owner_(owner), enc_(std::move(enc)), vision_ssd_(vision_ssd) {}

    bool reads_patches() const override { return false; }
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override {
        if (!enc_) return {model::Status::NotImplemented, "muse_glimmer: started without --vision"};
        std::string err;
        if (!enc_->encode(data, bytes, rows, err)) return {model::Status::Error, "muse_glimmer: " + err};
        const size_t width = (size_t) enc_->config().text_hidden;
        if (width == 0 || rows.size() % width != 0)
            return {model::Status::Error, "muse_glimmer: vision encoder returned a malformed row block"};
        n_rows = (int) (rows.size() / width);
        grid = {};
        return {};
    }
    void images_done() override {}
    bool shed_vision_idle(int64_t idle_s) override {
        return enc_ && vision_ssd_ && enc_->shed_idle(idle_s);
    }
    bool vision_host_resident() const override {
        return enc_ && vision_ssd_ && enc_->host_resident();
    }

    model::Result set_low_memory(bool low, int64_t& expert_slots) override {
        return set_low_memory_ram(low, expert_slots, -1);
    }
    model::Result set_low_memory_ram(bool low, int64_t& expert_slots, int64_t ram_keep_mib) override {
        if (low) {
            if (model::Result r = inner().set_low_memory(true, expert_slots); !r.ok()) return r;
            return owner_ ? owner_->sleep_dense_ram(true, ram_keep_mib) : model::Result{};
        }
        if (owner_) {
            if (model::Result r = owner_->sleep_dense_ram(false, ram_keep_mib); !r.ok()) return r;
        }
        return inner().set_low_memory(false, expert_slots);
    }
    uint64_t dense_slab_bytes() const override { return owner_ ? owner_->dense_slab_bytes() : 0; }
    uint64_t shed_dense(uint64_t bytes, std::string& err) override {
        return owner_ ? owner_->shed_dense(bytes, err) : 0;
    }
    uint64_t map_dense(uint64_t bytes, std::string& err) override {
        return owner_ ? owner_->map_dense(bytes, err) : 0;
    }

    std::string info_words() const override {
        std::string s = inner().info_words();
        auto set_kv = [&](const std::string& key, uint64_t val) {
            const size_t at = s.find(key);
            if (at == std::string::npos) {
                s += " " + key + std::to_string(val);
            } else {
                const size_t end = s.find(' ', at);
                s.replace(at, (end == std::string::npos ? s.size() : end) - at, key + std::to_string(val));
            }
        };
        set_kv("host_embedding_bytes=", owner_ ? owner_->host_embedding_bytes() : 0);
        set_kv("host_vision_bytes=", enc_ ? enc_->weights_bytes() : 0);
        set_kv("dense_slab_bytes=", owner_ ? owner_->dense_slab_bytes() : 0);
        return s;
    }

private:
    MuseGlimmerModel* owner_ = nullptr;
    std::shared_ptr<VisionEncoder> enc_;
    bool vision_ssd_ = false;
};

}  // namespace

model::Result MuseGlimmerModel::attach(const model::LoadRequest&,
                                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (!dense_) return {model::Status::Error, "muse_glimmer: model was not planned"};
    if (cudaSetDevice(device_) != cudaSuccess) return {model::Status::Error, "muse_glimmer: cudaSetDevice failed"};
    std::string err;
    if (!dense::attach_drafter(*dense_, err)) return {model::Status::Error, err};
    sessions.clear();
    sessions.reserve((size_t) sessions_);
    for (int i = 0; i < sessions_; ++i) {
        auto s = dense::make_session(*dense_, err);
        if (!s) return {model::Status::Error, err};
        auto wrapped = std::make_unique<MuseSession>(this, std::move(s), vision_, vision_ssd_);
        sessions.push_back(std::move(wrapped));
    }
    return {};
}

}  // namespace moengine::models::muse_glimmer
