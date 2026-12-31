// src/core/slot_modifiers.cpp - Implementation of SlotModifier, SteeringBank, LoraPool, and ModifierTable.
#include "moengine/core/slot_modifiers.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>

namespace moengine::core {
namespace {

constexpr uint32_t kSteerModeMask = kSteerProjectOut | kSteerAdditive;
constexpr int kMtpWarmupWindows = 4;

uint64_t fnv1a_mix(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (8 * i)) & 0xFFu;
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace

CacheModifierKey make_cache_modifier_key(const SlotModifier& m, int32_t lora_milli, uint64_t transform_hash) {
    CacheModifierKey k;
    k.transform_hash = transform_hash;
    if (m.lora_id >= 0) {
        k.lora_id = m.lora_id;
        k.lora_milli = lora_milli;
    }
    const bool steer_on = m.steer_id >= 0 && std::isfinite(m.steer_alpha) && std::fabs(m.steer_alpha) >= 5e-4f;
    if (steer_on) {
        k.steer_id = m.steer_id;
        const double scaled = static_cast<double>(m.steer_alpha) * 1000.0;
        constexpr double kMaxMilli = static_cast<double>(std::numeric_limits<int32_t>::max());
        constexpr double kMinMilli = static_cast<double>(std::numeric_limits<int32_t>::min());
        const double clamped = std::max(kMinMilli, std::min(kMaxMilli, scaled));
        k.alpha_milli = static_cast<int32_t>(std::lround(clamped));
        k.steer_mode = m.flags & kSteerModeMask;
    }
    return k;
}

uint64_t modifier_cache_hash(const CacheModifierKey& k) {
    uint64_t h = 14695981039346656037ull;
    h = fnv1a_mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.lora_id)));
    h = fnv1a_mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.steer_id)));
    h = fnv1a_mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.alpha_milli)));
    h = fnv1a_mix(h, static_cast<uint64_t>(k.steer_mode));
    h = fnv1a_mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.lora_milli)));
    h = fnv1a_mix(h, k.transform_hash);
    return h;
}

uint64_t conversation_state_hash(const ConversationStateKey& k) {
    if (k.is_base()) return 0;   // an older store's keys are of the base state: keep them valid
    return fnv1a_mix(modifier_cache_hash(k.mod) ^ (k.cvec ? 0x9E3779B97F4A7C15ull : 0ull), 0xC2B2AE3D27D4EB4Full);
}

int32_t SteeringBank::register_set(SteeringVectorSet set, std::string& err) {
    if (set.name.empty()) {
        err = "SteeringBank: vector set name cannot be empty";
        return -1;
    }
    if (name_to_id_.find(set.name) != name_to_id_.end()) {
        err = "SteeringBank: duplicate vector set '" + set.name + "'";
        return -1;
    }
    if (set.n_layers <= 0 || set.hidden_size <= 0) {
        err = "SteeringBank: invalid n_layers or hidden_size";
        return -1;
    }
    if (set.n_streams < 1 || set.n_points < 1) {
        err = "SteeringBank: n_streams and n_points must be at least 1";
        return -1;
    }
    const size_t slices = static_cast<size_t>(set.n_layers) * static_cast<size_t>(set.n_streams) *
                          static_cast<size_t>(set.n_points);
    const size_t expected = slices * static_cast<size_t>(set.hidden_size);
    if (set.vectors.size() != expected) {
        err = "SteeringBank: vector element count mismatch";
        return -1;
    }
    if ((set.mode & kSteerModeMask) == 0) {
        err = "SteeringBank: mode must specify kSteerProjectOut or kSteerAdditive";
        return -1;
    }

    if (set.mode & kSteerProjectOut) {
        for (size_t s = 0; s < slices; ++s) {
            float* row = set.vectors.data() + s * static_cast<size_t>(set.hidden_size);
            double norm_sq = 0.0;
            for (int32_t i = 0; i < set.hidden_size; ++i) {
                if (!std::isfinite(row[i])) {
                    err = "SteeringBank: non-finite value in vector set '" + set.name + "'";
                    return -1;
                }
                norm_sq += static_cast<double>(row[i]) * static_cast<double>(row[i]);
            }
            if (!set.keep_scale && norm_sq > 0.0) {
                const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm_sq));
                for (int32_t i = 0; i < set.hidden_size; ++i) row[i] *= inv_norm;
            }
        }
    } else {
        for (const float x : set.vectors) {
            if (!std::isfinite(x)) {
                err = "SteeringBank: non-finite value in vector set '" + set.name + "'";
                return -1;
            }
        }
    }

    const int32_t id = static_cast<int32_t>(sets_.size());
    name_to_id_.emplace(set.name, id);
    sets_.push_back(std::move(set));
    return id;
}

int32_t SteeringBank::find_id(const std::string& name) const {
    auto it = name_to_id_.find(name);
    return it == name_to_id_.end() ? -1 : it->second;
}

const SteeringVectorSet* SteeringBank::get(int32_t steer_id) const {
    if (steer_id < 0 || static_cast<size_t>(steer_id) >= sets_.size()) return nullptr;
    return &sets_[static_cast<size_t>(steer_id)];
}

size_t SteeringBank::total_bf16_vram_bytes() const {
    size_t total = 0;
    for (const auto& s : sets_) total += s.bf16_vram_bytes();
    return total;
}

bool SteeringBank::apply_layer_f32(const SlotModifier& mod, int32_t layer, float* hidden, int32_t hidden_size) const {
    return apply_point_f32(mod, layer, 0, 1, hidden, hidden_size);   // the end of the layer: the post-FFN hook
}

bool SteeringBank::apply_point_f32(const SlotModifier& mod, int32_t layer, int32_t stream, int32_t point, float* hidden,
                                   int32_t hidden_size) const {
    if (mod.steer_id < 0 || mod.steer_alpha == 0.0f) return true;
    const SteeringVectorSet* set = get(mod.steer_id);
    if (!set || layer < 0 || layer >= set->n_layers || hidden == nullptr || hidden_size != set->hidden_size) {
        return false;
    }
    if (set->n_points == 1 && point == 0) return true;   // a single-hook set applies at the end of the layer only
    const int32_t pt = set->n_points >= 2 ? point : 0;
    if (pt < 0 || pt >= set->n_points) return false;
    // a set that holds a direction per stream is indexed by the row's stream; a model with another stream count reads
    // direction 0 (the kernels' rule, `n_streams == hc ? stream : 0`)
    const int32_t st = (set->n_streams > 1 && stream >= 0 && stream < set->n_streams) ? stream : 0;
    const float* v = set->vectors.data() + (((static_cast<size_t>(layer) * static_cast<size_t>(set->n_streams) +
                                              static_cast<size_t>(st)) * static_cast<size_t>(set->n_points) +
                                             static_cast<size_t>(pt)) * static_cast<size_t>(hidden_size));
    const uint32_t mode = (mod.flags & kSteerModeMask) ? (mod.flags & kSteerModeMask) : set->mode;
    if (mode & kSteerProjectOut) {
        double dot = 0.0;
        for (int32_t i = 0; i < hidden_size; ++i) dot += static_cast<double>(hidden[i]) * static_cast<double>(v[i]);
        const float coeff = static_cast<float>(dot) * mod.steer_alpha;
        for (int32_t i = 0; i < hidden_size; ++i) hidden[i] -= coeff * v[i];
        return true;
    }
    if (mode & kSteerAdditive) {
        for (int32_t i = 0; i < hidden_size; ++i) hidden[i] += mod.steer_alpha * v[i];
        return true;
    }
    return false;
}

bool is_v1_supported_lora_target(const std::string& module_name, std::string* reason) {
    // Reject raw N-gram / PLE hash tables (20.5 GB frozen table shared across all slots)
    if (module_name.find("per_layer_token_embd") != std::string::npos ||
        module_name.find("ngram_table") != std::string::npos ||
        module_name.find("engram_table") != std::string::npos) {
        if (reason) *reason = "raw N-gram/PLE lookup table must remain frozen and shared across slots";
        return false;
    }
    // Reject routed MoE experts (kept out of v1 to avoid 1-2 GB LoRA bloat and CPU-miss LoRA overhead)
    if (module_name.find(".experts.") != std::string::npos &&
        module_name.find("shared_expert") == std::string::npos) {
        if (reason) *reason = "routed MoE expert LoRAs are out of scope for v1 (use attention/shared/PLE projections)";
        return false;
    }
    // Accept attention projections, shared experts, and small Engram/PLE per-layer projections
    static const char* kAllowed[] = {
        "q_proj", "k_proj", "v_proj", "o_proj", "q_a_proj", "q_b_proj", "kv_a_proj", "kv_b_proj",
        "shared_expert", "ple_proj", "engram_proj", "linear_attn", "in_proj", "out_proj"
    };
    for (const char* tok : kAllowed) {
        if (module_name.find(tok) != std::string::npos) return true;
    }
    if (reason) *reason = "module '" + module_name + "' is not in the v1 dense/attention/shared/PLE LoRA allowlist";
    return false;
}

LoraPool::LoraPool(uint64_t vram_budget_bytes, float mtp_bypass_threshold)
    : vram_budget_bytes_(vram_budget_bytes), mtp_bypass_threshold_(mtp_bypass_threshold) {}

int32_t LoraPool::register_adapter(const LoraAdapterMeta& meta, std::string& err) {
    if (meta.name.empty()) { err = "LoraPool: adapter name cannot be empty"; return -1; }
    if (name_to_id_.find(meta.name) != name_to_id_.end()) {
        err = "LoraPool: duplicate adapter '" + meta.name + "'";
        return -1;
    }
    if (meta.rank <= 0 || meta.vram_bytes == 0) {
        err = "LoraPool: rank and vram_bytes must be > 0";
        return -1;
    }
    if (!std::isfinite(meta.alpha)) {
        err = "LoraPool: alpha must be finite";
        return -1;
    }
    if (meta.vram_bytes > vram_budget_bytes_) {
        err = "LoraPool: adapter '" + meta.name + "' exceeds VRAM budget";
        return -1;
    }
    for (const std::string& m : meta.target_modules) {
        std::string why;
        if (!is_v1_supported_lora_target(m, &why)) {
            err = "LoraPool: unsupported target '" + m + "': " + why;
            return -1;
        }
    }
    const int32_t id = static_cast<int32_t>(entries_.size());
    name_to_id_.emplace(meta.name, id);
    Entry e;
    e.meta = meta;
    entries_.push_back(std::move(e));
    return id;
}

int32_t LoraPool::find_id(const std::string& name) const {
    auto it = name_to_id_.find(name);
    return it == name_to_id_.end() ? -1 : it->second;
}

bool LoraPool::acquire(int32_t lora_id, std::string& err) {
    if (lora_id < 0 || static_cast<size_t>(lora_id) >= entries_.size()) {
        err = "LoraPool: invalid lora_id";
        return false;
    }
    Entry& target = entries_[static_cast<size_t>(lora_id)];
    if (target.resident) {
        target.active_pins++;
        target.last_use_tick = ++tick_;
        return true;
    }

    // Evict idle LRU adapters until target fits inside vram_budget_bytes_.
    while (resident_bytes_ + target.meta.vram_bytes > vram_budget_bytes_) {
        int32_t victim = -1;
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            if (e.resident && e.active_pins == 0 && e.last_use_tick < oldest) {
                oldest = e.last_use_tick;
                victim = static_cast<int32_t>(i);
            }
        }
        if (victim < 0) {
            err = "LoraPool: VRAM budget exhausted by actively pinned adapters (return 429/503 backpressure)";
            return false;
        }
        Entry& v = entries_[static_cast<size_t>(victim)];
        v.resident = false;
        resident_bytes_ -= v.meta.vram_bytes;
    }

    target.resident = true;
    target.active_pins = 1;
    target.last_use_tick = ++tick_;
    resident_bytes_ += target.meta.vram_bytes;
    return true;
}

void LoraPool::release(int32_t lora_id) {
    if (lora_id < 0 || static_cast<size_t>(lora_id) >= entries_.size()) return;
    Entry& e = entries_[static_cast<size_t>(lora_id)];
    if (e.active_pins > 0) --e.active_pins;
    e.last_use_tick = ++tick_;
}

void LoraPool::record_mtp_window(int32_t lora_id, int accepted, int drafted) {
    if (lora_id < 0 || static_cast<size_t>(lora_id) >= entries_.size() || drafted <= 0) return;
    Entry& e = entries_[static_cast<size_t>(lora_id)];
    const float rate = std::clamp(static_cast<float>(accepted) / static_cast<float>(drafted), 0.0f, 1.0f);
    e.mtp_ema = e.mtp_windows == 0 ? rate : (0.75f * e.mtp_ema + 0.25f * rate);
    ++e.mtp_windows;
}

bool LoraPool::should_bypass_mtp(int32_t lora_id) const {
    if (lora_id < 0 || static_cast<size_t>(lora_id) >= entries_.size()) return false;
    const Entry& e = entries_[static_cast<size_t>(lora_id)];
    return e.mtp_windows >= kMtpWarmupWindows && e.mtp_ema < mtp_bypass_threshold_;
}

bool LoraPool::is_resident(int32_t lora_id) const {
    if (lora_id < 0 || static_cast<size_t>(lora_id) >= entries_.size()) return false;
    return entries_[static_cast<size_t>(lora_id)].resident;
}

int LoraPool::active_pins(int32_t lora_id) const {
    if (lora_id < 0 || static_cast<size_t>(lora_id) >= entries_.size()) return 0;
    return entries_[static_cast<size_t>(lora_id)].active_pins;
}

uint64_t lora_tensor_vram_bytes(const std::vector<LoraTensor>& tensors) {
    uint64_t bytes = 0;
    for (const auto& t : tensors) bytes += (t.a.size() + t.b.size()) * 2;   // resident as bf16
    return bytes;
}

bool validate_lora_factors(int32_t rank, const std::vector<LoraTensor>& tensors, std::string& err) {
    if (tensors.empty()) { err = "LoraPool: adapter holds no factors"; return false; }
    std::string why;
    for (const auto& t : tensors) {
        if (!is_v1_supported_lora_target(t.module, &why)) {
            err = "LoraPool: unsupported target '" + t.module + "': " + why;
            return false;
        }
        if (t.rank <= 0 || t.rank != rank) { err = "LoraPool: factor rank does not match the adapter"; return false; }
        if (t.in_dim <= 0 || t.out_dim <= 0 || t.a.size() != static_cast<size_t>(t.rank) * static_cast<size_t>(t.in_dim) ||
            t.b.size() != static_cast<size_t>(t.out_dim) * static_cast<size_t>(t.rank)) {
            err = "LoraPool: factor extents do not match its rank";
            return false;
        }
        for (const float v : t.a) if (!std::isfinite(v)) { err = "LoraPool: non-finite factor in '" + t.module + "'"; return false; }
        for (const float v : t.b) if (!std::isfinite(v)) { err = "LoraPool: non-finite factor in '" + t.module + "'"; return false; }
    }
    return true;
}

bool LoraPool::attach_tensors(int32_t lora_id, std::vector<LoraTensor> tensors, std::string& err) {
    if (lora_id < 0 || static_cast<size_t>(lora_id) >= entries_.size()) {
        err = "LoraPool: invalid lora_id";
        return false;
    }
    Entry& e = entries_[static_cast<size_t>(lora_id)];
    if (!validate_lora_factors(e.meta.rank, tensors, err)) return false;
    const uint64_t bytes = lora_tensor_vram_bytes(tensors);
    if (bytes > vram_budget_bytes_) {
        err = "LoraPool: adapter '" + e.meta.name + "' exceeds VRAM budget";
        return false;
    }
    if (e.resident) resident_bytes_ = resident_bytes_ - e.meta.vram_bytes + bytes;
    e.meta.vram_bytes = bytes;
    e.tensors = std::move(tensors);
    ++tensor_epoch_;
    return true;
}

const std::vector<LoraTensor>* LoraPool::tensors(int32_t lora_id) const {
    if (lora_id < 0 || static_cast<size_t>(lora_id) >= entries_.size()) return nullptr;
    return &entries_[static_cast<size_t>(lora_id)].tensors;
}

const LoraAdapterMeta* LoraPool::meta(int32_t lora_id) const {
    if (lora_id < 0 || static_cast<size_t>(lora_id) >= entries_.size()) return nullptr;
    return &entries_[static_cast<size_t>(lora_id)].meta;
}

float LoraPool::adapter_scale(int32_t lora_id) const {
    const LoraAdapterMeta* m = meta(lora_id);
    if (m == nullptr || m->rank <= 0 || !std::isfinite(m->alpha)) return 1.0f;
    const float s = m->alpha / static_cast<float>(m->rank);
    return std::isfinite(s) ? s : 1.0f;
}

int32_t LoraPool::module_index(int32_t lora_id, const std::string& module) const {
    const std::vector<LoraTensor>* ts = tensors(lora_id);
    if (ts == nullptr) return -1;
    for (size_t i = 0; i < ts->size(); ++i)
        if ((*ts)[i].module == module) return static_cast<int32_t>(i);
    return -1;
}

bool LoraPool::delta_f32(int32_t lora_id, int32_t module, const float* x, float* y, float scale) const {
    const std::vector<LoraTensor>* ts = tensors(lora_id);
    if (ts == nullptr || module < 0 || static_cast<size_t>(module) >= ts->size() || x == nullptr || y == nullptr) {
        return false;
    }
    const LoraTensor& t = (*ts)[static_cast<size_t>(module)];
    const float effective_scale = scale * adapter_scale(lora_id);
    if (!std::isfinite(scale) || !std::isfinite(effective_scale)) return false;
    std::vector<float> ax(static_cast<size_t>(t.rank), 0.0f);
    for (int32_t r = 0; r < t.rank; ++r) {   // A x
        const float* row = t.a.data() + static_cast<size_t>(r) * static_cast<size_t>(t.in_dim);
        float acc = 0.0f;
        for (int32_t i = 0; i < t.in_dim; ++i) acc += row[i] * x[i];
        ax[static_cast<size_t>(r)] = acc;
    }
    for (int32_t o = 0; o < t.out_dim; ++o) {   // y += request_scale * (alpha / rank) * B (A x)
        const float* row = t.b.data() + static_cast<size_t>(o) * static_cast<size_t>(t.rank);
        float acc = 0.0f;
        for (int32_t r = 0; r < t.rank; ++r) acc += row[r] * ax[static_cast<size_t>(r)];
        y[o] += effective_scale * acc;
    }
    return true;
}

namespace {

/// Little-endian reads of the container's table; every one is bounds-checked against `bytes`.
struct Reader {
    const uint8_t* p = nullptr;
    size_t left = 0;
    bool u16(uint16_t& v) {
        if (left < 2) return false;
        v = static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(p[1]) << 8;
        p += 2; left -= 2;
        return true;
    }
    bool u32(uint32_t& v) {
        if (left < 4) return false;
        v = static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 | static_cast<uint32_t>(p[2]) << 16 |
            static_cast<uint32_t>(p[3]) << 24;
        p += 4; left -= 4;
        return true;
    }
    bool u64(uint64_t& v) {
        uint32_t lo = 0, hi = 0;
        if (!u32(lo) || !u32(hi)) return false;
        v = static_cast<uint64_t>(lo) | static_cast<uint64_t>(hi) << 32;
        return true;
    }
    bool f32(float& v) {
        uint32_t bits = 0;
        if (!u32(bits)) return false;
        std::memcpy(&v, &bits, sizeof v);
        return true;
    }
    bool str(std::string& v) {
        uint16_t n = 0;
        if (!u16(n) || left < n) return false;
        v.assign(reinterpret_cast<const char*>(p), n);
        p += n; left -= n;
        return true;
    }
};

}  // namespace

bool lora_pool_load_named(const uint8_t* data, size_t bytes, LoraPool& pool, const std::string& name_override,
                          std::string& err) {
    constexpr char kMagic[8] = {'M', 'O', 'E', 'N', 'G', 'L', 'O', 'R'};
    constexpr uint32_t kVersion = 1;
    if (data == nullptr || bytes < 24 || std::memcmp(data, kMagic, sizeof kMagic) != 0) {
        err = "LoraPool: not a legacy `MOENGLOR` container";
        return false;
    }
    Reader head{data + 8, bytes - 8};
    uint32_t version = 0, n_adapters = 0;
    uint64_t blob_bytes = 0;
    if (!head.u32(version) || !head.u32(n_adapters) || !head.u64(blob_bytes) || version != kVersion ||
        blob_bytes > bytes - 24 || n_adapters == 0 || n_adapters > 1024) {
        err = "LoraPool: unsupported or truncated container";
        return false;
    }
    const uint8_t* blob = data + bytes - blob_bytes;
    if (!name_override.empty() && n_adapters != 1) {
        err = "LoraPool: a container holding several adapters cannot take one overriding name";
        return false;
    }
    struct Pending {
        LoraAdapterMeta meta;
        std::vector<LoraTensor> tensors;
    };
    std::vector<Pending> pending;
    pending.reserve(n_adapters);
    for (uint32_t a = 0; a < n_adapters; ++a) {
        Pending ad;
        uint32_t rank = 0, n_modules = 0;
        if (!head.str(ad.meta.name) || !head.u32(rank) || !head.f32(ad.meta.alpha) || !head.u32(n_modules) ||
            rank == 0 || rank > 1024 || n_modules == 0 || n_modules > 65536) {
            err = "LoraPool: malformed adapter record";
            return false;
        }
        if (!name_override.empty()) ad.meta.name = name_override;
        ad.meta.rank = static_cast<int32_t>(rank);
        for (uint32_t m = 0; m < n_modules; ++m) {
            LoraTensor t;
            uint32_t in_dim = 0, out_dim = 0, mrank = 0, flags = 0;
            uint64_t a_off = 0, b_off = 0;
            if (!head.str(t.module) || !head.u32(in_dim) || !head.u32(out_dim) || !head.u32(mrank) || !head.u32(flags) ||
                !head.u64(a_off) || !head.u64(b_off) || in_dim == 0 || out_dim == 0 || mrank != rank || flags != 0) {
                err = "LoraPool: malformed module record";
                return false;
            }
            t.rank = static_cast<int32_t>(mrank);
            t.in_dim = static_cast<int32_t>(in_dim);
            t.out_dim = static_cast<int32_t>(out_dim);
            const uint64_t a_bytes = static_cast<uint64_t>(mrank) * in_dim * sizeof(float);
            const uint64_t b_bytes = static_cast<uint64_t>(out_dim) * mrank * sizeof(float);
            if (a_off > blob_bytes || b_off > blob_bytes || a_bytes > blob_bytes - a_off || b_bytes > blob_bytes - b_off) {
                err = "LoraPool: factor offsets outside the container";
                return false;
            }
            t.a.resize(static_cast<size_t>(mrank) * in_dim);
            t.b.resize(static_cast<size_t>(out_dim) * mrank);
            std::memcpy(t.a.data(), blob + a_off, static_cast<size_t>(a_bytes));
            std::memcpy(t.b.data(), blob + b_off, static_cast<size_t>(b_bytes));
            ad.meta.target_modules.push_back(t.module);
            ad.tensors.push_back(std::move(t));
        }
        ad.meta.vram_bytes = lora_tensor_vram_bytes(ad.tensors);
        pending.push_back(std::move(ad));
    }
    if (head.left != blob_bytes) {   // the table must end exactly where the blob starts
        err = "LoraPool: the container's table and blob do not line up";
        return false;
    }
    // everything is validated before the pool changes: a rejected container leaves it as it was
    std::set<std::string> names;
    for (const Pending& ad : pending) {
        if (ad.meta.name.empty()) { err = "LoraPool: adapter name cannot be empty"; return false; }
        if (pool.find_id(ad.meta.name) >= 0 || !names.insert(ad.meta.name).second) {
            err = "LoraPool: duplicate adapter '" + ad.meta.name + "'";
            return false;
        }
        if (ad.meta.rank <= 0 || ad.meta.vram_bytes == 0 || ad.meta.vram_bytes > pool.vram_budget_bytes()) {
            err = "LoraPool: adapter '" + ad.meta.name + "' does not fit the VRAM budget";
            return false;
        }
        if (!validate_lora_factors(ad.meta.rank, ad.tensors, err)) return false;
    }
    for (size_t i = 0; i < pending.size(); ++i) {
        const int32_t id = pool.register_adapter(pending[i].meta, err);
        if (id < 0) return false;   // validated above: only a duplicate name can still refuse
        if (!pool.attach_tensors(id, std::move(pending[i].tensors), err)) return false;
    }
    return true;
}

bool lora_pool_load(const uint8_t* data, size_t bytes, LoraPool& pool, std::string& err) {
    return lora_pool_load_named(data, bytes, pool, std::string(), err);
}

ModifierTable::ModifierTable(int32_t max_slots) : slots_(static_cast<size_t>(std::max<int32_t>(1, max_slots))) {}

bool ModifierTable::set_slot(int32_t slot, SlotModifier mod) {
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return false;
    slots_[static_cast<size_t>(slot)] = mod;
    dirty_ = true;
    return true;
}

void ModifierTable::clear_slot(int32_t slot) {
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return;
    slots_[static_cast<size_t>(slot)] = SlotModifier{};
    dirty_ = true;
}

bool ModifierTable::set_all(const std::vector<SlotModifier>& mods) {
    if (mods.size() > slots_.size()) return false;
    for (size_t i = 0; i < slots_.size(); ++i) slots_[i] = i < mods.size() ? mods[i] : SlotModifier{};
    dirty_ = true;
    return true;
}

const SlotModifier& ModifierTable::slot(int32_t slot) const {
    static const SlotModifier kEmpty{};
    if (slot < 0 || static_cast<size_t>(slot) >= slots_.size()) return kEmpty;
    return slots_[static_cast<size_t>(slot)];
}

bool ModifierTable::has_any_active_lora() const {
    for (const auto& s : slots_) if (s.lora_id >= 0) return true;
    return false;
}

bool ModifierTable::has_any_active_steering() const {
    for (const auto& s : slots_) if (s.steer_id >= 0 && s.steer_alpha != 0.0f) return true;
    return false;
}

}  // namespace moengine::core
