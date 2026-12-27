// src/models/qwen4exp/load/direct_meta.cpp - config.json as the pack's metadata.  See the header.
#include "moengine/models/qwen4exp/load/direct_meta.hpp"

#include "moengine/core/model_file.hpp"
#include "moengine/kernels/cpu/native_expert.hpp"
#include "moengine/models/qwen4exp/kernels/ngram.hpp"

#include <cmath>
#include <cstdio>

namespace moengine::models::qwen4exp::load {
namespace {

// transformers' defaults for the fields a config may leave out (Qwen4MoeTextConfig), and the dense tower's own.
struct Defaults {
    int64_t hidden = 2048, layers = 40, heads = 16, kv_heads = 2, head_dim = 256, context = 32768, vocab = 248320;
    double eps = 1e-6, theta_missing = 0.0;
    int64_t gdn_conv = 4, gdn_k_dim = 128, gdn_v_dim = 128, gdn_k_heads = 16, gdn_v_heads = 32;
    int64_t moe_ff = 512, shared_ff = 512, used = 10, experts = 512, hc = 4, hc_lr = 320;
    int64_t ple_conv = 4, ngram = 3, heads_per_ngram = 8, vocab_base = 20000000, vocab_div = 128, seed = 1234, parts = 512;
    int64_t idx_heads = 4, idx_kv_heads = 1, idx_dim = 256, idx_budget = 2048, idx_ratio = 4;
};

constexpr uint64_t kMask64 = ~0ull;
constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ull, kM1 = 0xBF58476D1CE4E5B9ull, kM2 = 0x94D049BB133111EBull;
constexpr int64_t kPrime1 = 10007;

uint64_t splitmix64(uint64_t v) {
    v += kGamma;
    v = (v ^ (v >> 30)) * kM1;
    v = (v ^ (v >> 27)) * kM2;
    return v ^ (v >> 31);
}

bool is_prime(int64_t v) {
    if (v < 2 || v % 2 == 0) return v == 2;
    for (int64_t d = 3; d * d <= v; d += 2)
        if (v % d == 0) return false;
    return true;
}

int64_t nth_prime_after(int64_t start, int64_t count) {
    int64_t p = start;
    for (int64_t i = 0; i < count; ++i) {
        ++p;
        while (!is_prime(p)) ++p;
    }
    return p;
}

bool is_text_type(const std::string& t) {
    return t == "qwen4_moe" || t == "qwen4_moe_text" || t == "qwen4_exp" || t == "qwen4_exp_text" || t == "qwen4" ||
           t == "qwen4_text";
}

bool is_dense_type(const std::string& t) { return t == "qwen4" || t == "qwen4_text"; }

// A number from either a JSON integer or a JSON float.
double num_of(const core::Json* j, double fallback) {
    if (j == nullptr || !j->is_number()) return fallback;
    return j->num();
}
int64_t int_of(const core::Json* j, int64_t fallback) {
    if (j == nullptr || !j->is_number()) return fallback;
    return j->i64();
}
bool bool_of(const core::Json* j, bool fallback) {
    if (j == nullptr) return fallback;
    if (j->type == core::Json::Type::Bool) return j->b;
    if (j->is_number()) return j->i64() != 0;
    return fallback;
}
std::string str_of(const core::Json* j, const std::string& fallback) {
    return j != nullptr && j->is_string() ? j->s : fallback;
}

}  // namespace

const char* layer_kind_name(LayerKind k) {
    return k == LayerKind::Linear ? "linear_attention" : "indexed_attention";
}

bool PleHash::matches(const PleHash& other) const {
    return multipliers == other.multipliers && vocab_sizes == other.vocab_sizes && offsets == other.offsets;
}

std::string PleHash::diff(const PleHash& other) const {
    auto first = [](const char* what, const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) -> std::string {
        if (a.size() != b.size()) return std::string(what) + " has " + std::to_string(a.size()) + " values, the config " +
                                                    std::to_string(b.size());
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i] != b[i])
                return std::string(what) + "[" + std::to_string(i) + "] is " + std::to_string(a[i]) + " in the checkpoint, " +
                       std::to_string(b[i]) + " from the config";
        return {};
    };
    for (const std::string& e : {first("layer_multipliers", multipliers, other.multipliers),
                                 first("head_vocab_sizes", vocab_sizes, other.vocab_sizes),
                                 first("head_offsets", offsets, other.offsets)})
        if (!e.empty()) return e;
    return {};
}

int64_t DirectMeta::expert_blob_bytes() const {
    // v6 NVFP4: gate and up (moe_ff rows of the hidden size), down (the hidden size over moe_ff rows), then the FP32
    // {s_gate, s_up, s_down, 0}
    const int64_t row_h = hidden / 64 * 36, row_f = moe_ff / 64 * 36;
    return 2 * moe_ff * row_h + hidden * row_f + (int64_t) kernels::cpu::kNvfp4Tail;
}

PleHash DirectMeta::ple_hash(int64_t table) const {
    PleHash h;
    const uint64_t half = std::max<int64_t>(1, ((int64_t) ((1ull << 63) - 1)) / std::max<int64_t>(vocab, 1) / 2);
    const uint64_t base = (uint64_t) (ple_seed + kPrime1 * table);
    for (int64_t i = 0; i < ple_ngram; ++i)
        h.multipliers.push_back(2 * (splitmix64((base + kGamma * (uint64_t) (i + 1)) & kMask64) % half) + 1);
    uint64_t offset = 0;
    for (int64_t head = 0; head < ple_heads(); ++head) {
        const uint64_t size = (uint64_t) nth_prime_after(ple_vocab_base - 1, table * ple_heads() + head + 1);
        h.vocab_sizes.push_back(size);
        h.offsets.push_back(offset);
        offset += size;
    }
    return h;
}

int64_t DirectMeta::ple_rows(int64_t table) const {
    const PleHash& h = ple_hash_effective(table);
    uint64_t total = 0;
    for (uint64_t v : h.vocab_sizes) total += v;
    if (ple_vocab_div <= 0) return (int64_t) total;
    return (int64_t) ((total + (uint64_t) ple_vocab_div - 1) / (uint64_t) ple_vocab_div * (uint64_t) ple_vocab_div);
}

bool DirectMeta::adopt_ple_hash(int64_t table, const PleHash& from_checkpoint, std::string& err) {
    if (table < 0 || table >= (int64_t) ple_layers.size()) {
        err = "the checkpoint carries n-gram constants for table " + std::to_string(table) + ", the config names " +
              std::to_string(ple_layers.size()) + " PLE layers";
        return false;
    }
    const PleHash computed = ple_hash(table);
    if (!computed.matches(from_checkpoint)) {
        // The tensors are the authority (they are what the module computed), but a config that disagrees means the two do
        // not describe one model: refuse rather than hashing with either.
        err = "the n-gram hash of table " + std::to_string(table) + " disagrees with config.json: " +
              from_checkpoint.diff(computed);
        return false;
    }
    if (ple_adopted_.size() <= (size_t) table) ple_adopted_.resize((size_t) table + 1);
    ple_adopted_[(size_t) table] = from_checkpoint;
    return true;
}

const PleHash& DirectMeta::ple_hash_effective(int64_t table) const {
    static const PleHash kEmpty;
    if (table < 0) return kEmpty;
    if ((size_t) table < ple_adopted_.size()) return ple_adopted_[(size_t) table];
    auto it = ple_computed_.find(table);
    if (it == ple_computed_.end()) it = ple_computed_.emplace(table, ple_hash(table)).first;
    return it->second;
}

bool DirectMeta::load(const std::string& dir, std::string& err) {
    std::vector<uint8_t> raw;
    const std::string path = dir + "/config.json";
    if (!core::read_range(core::FileRange(path), raw, err)) return false;
    return from_json(std::string(raw.begin(), raw.end()), err);
}

bool DirectMeta::from_json(const std::string& json, std::string& err) {
    const Defaults d;
    core::Json root;
    if (!core::parse_json(json.data(), json.size(), root, err)) { err = "config.json: " + err; return false; }
    if (!root.is_object()) { err = "config.json: not an object"; return false; }
    const core::Json* tc = root.get("text_config");
    const core::Json& c = tc != nullptr && tc->is_object() ? *tc : root;
    auto get = [&](const char* k) { return c.get(k) != nullptr ? c.get(k) : root.get(k); };

    model_type = str_of(get("model_type"), {});
    if (!is_text_type(model_type)) {
        err = "config.json: model_type '" + model_type + "' is not a Qwen4 text tower";
        return false;
    }
    const bool dense_tower = is_dense_type(model_type);
    hidden = int_of(get("hidden_size"), d.hidden);
    layers = int_of(get("num_hidden_layers"), d.layers);
    heads = int_of(get("num_attention_heads"), d.heads);
    kv_heads = int_of(get("num_key_value_heads"), d.kv_heads);
    head_dim = int_of(get("head_dim"), d.head_dim);
    eps = num_of(get("rms_norm_eps"), d.eps);
    context = int_of(get("max_position_embeddings"), d.context);
    vocab = int_of(get("vocab_size"), d.vocab);
    gdn_conv = int_of(get("linear_conv_kernel_dim"), d.gdn_conv);
    gdn_k_dim = int_of(get("linear_key_head_dim"), d.gdn_k_dim);
    gdn_v_dim = int_of(get("linear_value_head_dim"), d.gdn_v_dim);
    gdn_k_heads = int_of(get("linear_num_key_heads"), d.gdn_k_heads);
    gdn_v_heads = int_of(get("linear_num_value_heads"), d.gdn_v_heads);
    moe_ff = dense_tower ? 0 : int_of(get("moe_intermediate_size"), d.moe_ff);
    shared_ff = dense_tower ? 0 : int_of(get("shared_expert_intermediate_size"), d.shared_ff);
    dense_ff = dense_tower ? int_of(get("intermediate_size"), 12288) : 0;
    used = dense_tower ? 0 : int_of(get("num_experts_per_tok"), d.used);
    experts = dense_tower ? 0 : int_of(get("num_experts"), d.experts);
    norm_topk = !dense_tower && bool_of(get("norm_topk_prob"), true);
    hc = int_of(get("hc_count"), d.hc);
    hc_lr = int_of(get("hc_lowrank"), d.hc_lr);
    idx_heads = int_of(get("indexer_n_heads"), dense_tower ? 16 : d.idx_heads);
    idx_kv_heads = int_of(get("indexer_kv_heads"), d.idx_kv_heads);
    idx_dim = int_of(get("indexer_head_dim"), d.idx_dim);
    idx_ratio = int_of(get("indexer_compress_ratio"), d.idx_ratio);
    idx_budget = int_of(get("indexer_budget"), d.idx_budget);
    ple_conv = int_of(get("ple_conv_kernel_size"), d.ple_conv);
    ple_ngram = int_of(get("ngram_size"), d.ngram);
    ple_heads_per_ngram = int_of(get("heads_per_ngram"), d.heads_per_ngram);
    ple_vocab_base = int_of(get("ngram_vocab_size_base"), d.vocab_base);
    ple_vocab_div = int_of(get("make_ngram_vocab_size_divisible_by"), d.vocab_div);
    ple_seed = int_of(get("seed"), d.seed);
    ple_parts = int_of(get("split_ngram_parts"), d.parts);
    ple_embed = int_of(get("ple_embed_dim"), 0);
    if (ple_embed == 0) ple_embed = hidden;
    gate_act = str_of(get("output_gate_type"), str_of(get("hidden_act"), "silu"));

    // the rotary: rope_parameters carries the theta, the partial factor and the mrope sections
    const core::Json* rope = get("rope_parameters");
    const core::Json* rp = rope != nullptr && rope->is_object() ? rope : get("rope_scaling");
    const core::Json* rp_ok = rp != nullptr && rp->is_object() ? rp : nullptr;
    double theta = num_of(rp_ok ? rp_ok->get("rope_theta") : nullptr, -1.0);
    if (theta < 0.0) theta = num_of(get("rope_theta"), d.theta_missing);
    rope_theta = theta;
    double partial = num_of(rp_ok ? rp_ok->get("partial_rotary_factor") : nullptr, -1.0);
    if (partial < 0.0) partial = num_of(get("partial_rotary_factor"), 1.0);
    rope_dim = (int64_t) ((double) head_dim * partial);
    mrope_section.clear();
    const core::Json* mr = rp_ok ? rp_ok->get("mrope_section") : nullptr;
    if (mr != nullptr && mr->is_array())
        for (const core::Json& x : mr->items) mrope_section.push_back(x.i64());
    mrope_interleaved = bool_of(rp_ok ? rp_ok->get("mrope_interleaved") : nullptr, false);

    // the token ids
    const core::Json* eos = get("eos_token_id");
    if (eos != nullptr && eos->is_array()) eos = eos->items.empty() ? nullptr : &eos->items.front();
    eos_token_id = eos != nullptr && eos->is_number() ? eos->i64() : -1;
    bos_token_id = int_of(get("bos_token_id"), -1);
    image_token_id = int_of(get("image_token_id"), -1);

    // the layer kinds: the config's list, else the interval rule
    kinds.clear();
    layer_types_given.clear();
    const core::Json* lt = get("layer_types");
    if (lt != nullptr && lt->is_array() && lt->items.size() == (size_t) layers) {
        for (const core::Json& x : lt->items) {
            const std::string k = x.is_string() ? x.s : std::string();
            layer_types_given.push_back(k == "full_attention" || k == "indexed_attention" ? 1 : 0);
            kinds.push_back(k == "full_attention" || k == "indexed_attention" ? LayerKind::Qsa : LayerKind::Linear);
        }
    } else {
        const int64_t step = std::max<int64_t>(1, int_of(get("full_attention_interval"), 4));
        for (int64_t i = 0; i < layers; ++i) kinds.push_back((i + 1) % step == 0 ? LayerKind::Qsa : LayerKind::Linear);
    }

    // the PLE layers: the config's 1-based ids, as 0-based indices in table order
    ple_layers.clear();
    const core::Json* ids = get("ple_layer_ids");
    if (ids != nullptr && ids->is_array() && !dense_tower) {
        std::vector<int64_t> sorted;
        for (const core::Json& x : ids->items)
            if (x.is_number()) sorted.push_back(x.i64() - 1);
        std::sort(sorted.begin(), sorted.end());
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
        ple_layers = std::move(sorted);
    }
    ple_adopted_.clear();
    ple_computed_.clear();
    return true;
}

std::string DirectMeta::validate() const {
    std::string bad;
    auto add = [&](const std::string& m) { bad += (bad.empty() ? "" : "; ") + m; };
    if ((int64_t) kinds.size() != layers) add("layer_types has " + std::to_string(kinds.size()) + " entries for " +
                                              std::to_string(layers) + " layers");
    if (heads <= 0 || kv_heads <= 0 || heads % kv_heads) add("attention heads are not a multiple of the KV heads");
    if (rope_dim <= 0 || rope_dim % 2 || rope_dim > head_dim) add("the rotary width does not fit the head");
    if (!mrope_section.empty()) {
        int64_t sum = 0;
        for (int64_t v : mrope_section) sum += v;
        if (sum != rope_dim / 2) add("mrope_section does not cover the rotary pairs");
    }
    if (dense()) {
        if (dense_ff <= 0) add("the dense MLP width must be positive");
    } else if (!(used > 0 && used <= experts)) {
        add("experts used must be in [1, experts]");
    }
    if (!dense() && used > 10) add("the engine picks at most 10 routed experts per token");
    if (gate_act != "silu" && gate_act != "sigmoid") add("the GDN output gate '" + gate_act + "' is neither silu nor sigmoid");
    if (hc <= 1) add("hc_count must be above 1");
    if (gdn_k_dim != gdn_v_dim) add("the GDN key and value heads must share a width");
    if (gdn_k_heads <= 0 || gdn_v_heads % gdn_k_heads) add("GDN value heads are not a multiple of its key heads");
    if (idx_kv_heads != 1) add("the QSA indexer has one key head");
    if (idx_ratio <= 0 || idx_budget % idx_ratio) add("the indexer budget is not whole compressed blocks");
    if (rope_dim > idx_dim) add("the attention rotary width does not fit the indexer head");
    if (rope_theta <= 0.0) add("no rope_theta in config.json");
    if (eps <= 0.0) add("no rms_norm_eps in config.json");
    if (ple_layers.size() > 1) add("the engine feeds one PLE module, the config names " + std::to_string(ple_layers.size()));
    if (!ple_layers.empty()) {
        if (ple_heads() <= 0 || ple_embed % ple_heads()) add("the PLE embedding does not split over its n-gram heads");
        if (eos_token_id < 0) add("eos_token_id must be set when a PLE module exists");
        for (int64_t l : ple_layers)
            if (l < 0 || l >= layers || kinds[(size_t) l] != LayerKind::Linear)
                add("PLE layer " + std::to_string(l + 1) + " is not a linear_attention layer in range");
        const int64_t hd = ple_head_dim();
        if (hd * kPleHeads != hidden || hd % 32 || hd > kernels::PLE_HEAD_DIM || (hidden != 2560 && hidden != 2048))
            add("the per-layer embeddings (rows of " + std::to_string(hd) + ", hidden " + std::to_string(hidden) +
                ") are built for sixteen rows of a sixteenth of a 2560 or 2048 hidden size");
    }
    // the interval the drop-in attention layers follow, and the built shapes
    int64_t interval = 0;
    for (int64_t i = 0; i < layers && interval == 0; ++i)
        if (kinds[(size_t) i] == LayerKind::Qsa) interval = i + 1;
    if (interval <= 0 || layers % interval) add("the layer count is not whole groups of the QSA interval");
    if (!dense()) {
        if (shared_ff != moe_ff) add("the shared expert width must equal the routed experts' width");
        if (moe_ff % 64 || hidden % 64) add("the expert widths are not whole NVFP4 blocks of 64");
    } else if (hidden % 64) {
        add("the hidden size is not whole NVFP4 blocks of 64");
    }
    bool built = false;
    for (const Shape& s : kShapes)
        if (s.embd == (int) hidden && s.heads == (int) heads && s.gdn_v == (int) gdn_v_heads &&
            s.idx_dim == (int) idx_dim && s.lr == (int) hc_lr && (dense() || s.ff == (int) moe_ff))
            built = true;
    if (!built)
        add("the widths (hidden, heads, GDN value heads, indexer, expert, hyper-connection rank) are none of the built "
            "shapes");
    return bad;
}

void DirectMeta::gguf_kv(std::map<std::string, MetaValue>& out) const {
    const std::string A = "qwen4exp.";
    auto ints = [](const std::vector<int64_t>& v) {
        MetaValue m;
        m.type = MetaType::ARRAY;
        m.count = v.size();
        m.elem = MetaType::I32;
        for (int64_t x : v) {
            MetaValue e;
            e.type = MetaType::I32;
            e.u = (uint64_t) (int64_t) (int32_t) x;
            m.items.push_back(e);
        }
        return m;
    };
    auto uints = [](const std::vector<uint64_t>& v) {
        MetaValue m;
        m.type = MetaType::ARRAY;
        m.count = v.size();
        m.elem = MetaType::I64;
        for (uint64_t x : v) {
            MetaValue e;
            e.type = MetaType::I64;
            e.u = x;
            m.items.push_back(e);
        }
        return m;
    };
    auto i32 = [](int64_t v) {
        MetaValue m;
        m.type = MetaType::I32;
        m.u = (uint64_t) (int64_t) (int32_t) v;
        return m;
    };
    auto i64 = [](int64_t v) {
        MetaValue m;
        m.type = MetaType::I64;
        m.u = (uint64_t) v;
        return m;
    };
    auto f64 = [](double v) {
        MetaValue m;
        m.type = MetaType::F64;
        m.f = v;
        return m;
    };
    auto str = [](const std::string& s) {
        MetaValue m;
        m.type = MetaType::STRING;
        m.s = s;
        return m;
    };
    auto boolean = [](bool b) {
        MetaValue m;
        m.type = MetaType::BOOL;
        m.u = b ? 1 : 0;
        return m;
    };

    out["general.architecture"] = str("qwen4exp");
    out["general.type"] = str("model");
    out["general.quantization_version"] = i32(2);
    out["general.sampling.temp"] = f64(kDefaultTemp);
    out["general.sampling.top_p"] = f64(kDefaultTopP);
    out["general.sampling.top_k"] = i32(kDefaultTopK);

    out[A + "block_count"] = i32(layers);
    out[A + "context_length"] = i64(context);
    out[A + "embedding_length"] = i32(hidden);
    out[A + "attention.head_count"] = i32(heads);
    out[A + "attention.head_count_kv"] = i32(kv_heads);
    out[A + "attention.key_length"] = i32(head_dim);
    out[A + "attention.value_length"] = i32(head_dim);
    out[A + "attention.layer_norm_rms_epsilon"] = f64(eps);
    out[A + "rope.dimension_count"] = i32(rope_dim);
    out[A + "rope.freq_base"] = f64(rope_theta);
    std::vector<int64_t> sections = mrope_section;
    while (sections.size() < 4) sections.push_back(0);
    sections.resize(4);
    out[A + "rope.dimension_sections"] = ints(sections);
    out[A + "rope.mrope_interleaved"] = boolean(mrope_interleaved);
    out[A + "ssm.conv_kernel"] = i32(gdn_conv);
    out[A + "ssm.state_size"] = i32(gdn_k_dim);
    out[A + "ssm.group_count"] = i32(gdn_k_heads);
    out[A + "ssm.time_step_rank"] = i32(gdn_v_heads);
    out[A + "ssm.inner_size"] = i32(gdn_value_width());
    out[A + "ssm.output_gate_activation"] = str(gate_act);
    std::vector<int64_t> recurrent;
    for (LayerKind k : kinds) recurrent.push_back(k == LayerKind::Linear ? 1 : 0);
    out[A + "attention.recurrent_layers"] = ints(recurrent);
    int64_t interval = 1;
    for (int64_t i = 0; i < layers; ++i)
        if (kinds[(size_t) i] == LayerKind::Qsa) { interval = i + 1; break; }
    out[A + "full_attention_interval"] = i32(interval);
    out[A + "hyper_connection.count"] = i32(hc);
    out[A + "hyper_connection.low_rank"] = i32(hc_lr);
    out[A + "attention.indexer.head_count"] = i32(idx_heads);
    out[A + "attention.indexer.key_length"] = i32(idx_dim);
    out[A + "attention.indexer.top_k"] = i32(idx_budget);
    std::vector<int64_t> compress;
    for (LayerKind k : kinds) compress.push_back(k == LayerKind::Qsa ? idx_ratio : 0);
    out[A + "attention.compress_ratios"] = ints(compress);

    if (dense()) {
        out[A + "feed_forward_length"] = i32(dense_ff);
        if (image_token_id >= 0) out[A + "image_token_id"] = i32(image_token_id);
        return;
    }
    out[A + "expert_count"] = i32(experts);
    out[A + "expert_used_count"] = i32(used);
    out[A + "expert_feed_forward_length"] = i32(moe_ff);
    out[A + "expert_shared_feed_forward_length"] = i32(shared_ff);
    out[A + "expert_weights_norm"] = boolean(norm_topk);
    out[A + "ple.eos_token_id"] = i32(eos_token_id);
    if (image_token_id >= 0) {
        out[A + "image_token_id"] = i32(image_token_id);
        out[A + "ple.image_token_id"] = i32(image_token_id);
    }
    if (!ple_layers.empty()) {
        out[A + "ple.layers"] = ints(ple_layers);
        out[A + "ple.ngram_size"] = i32(ple_ngram);
        out[A + "ple.heads_per_ngram"] = i32(ple_heads_per_ngram);
        out[A + "ple.conv_kernel"] = i32(ple_conv);
        out[A + "embedding_length_per_layer_input"] = i32(ple_head_dim());
        // the first table's keys carry no index; a second one would be `ple.1.` (the engine feeds one)
        for (size_t t = 0; t < ple_layers.size(); ++t) {
            const std::string q = A + "ple." + (t == 0 ? std::string() : std::to_string(t) + ".");
            const PleHash& h = ple_hash_effective((int64_t) t);
            out[q + "layer_multipliers"] = uints(h.multipliers);
            out[q + "head_vocab_sizes"] = uints(h.vocab_sizes);
            out[q + "head_offsets"] = uints(h.offsets);
        }
    }
}

}  // namespace moengine::models::qwen4exp::load
