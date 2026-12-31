// moengine/core/slot_modifiers.hpp - CUDA-graph-friendly per-slot modifier descriptors,
// runtime abliteration / thinking-level SteeringBank, and bounded-VRAM LoraPool.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace moengine::core {

/// Bitmask flags stored in SlotModifier::flags.
inline constexpr uint32_t kSteerProjectOut = 1u << 0;  ///< Rank-1 orthogonalization: h' = h - alpha * (h . r) * r
inline constexpr uint32_t kSteerAdditive   = 1u << 1;  ///< Additive steering (e.g., thinking level): h' = h + alpha * t
inline constexpr uint32_t kModifierBypassMtp = 1u << 2; ///< Throttle/bypass base MTP draft head for this slot

/// 16-byte POD per-slot descriptor copied into a fixed device buffer so decoded CUDA graphs
/// remain valid across any live mix of base, abliterated, steered, and LoRA requests.
struct alignas(16) SlotModifier {
    int32_t lora_id = -1;      ///< -1 = base weights only; >= 0 = active resident slot in LoraPool
    int32_t steer_id = -1;     ///< -1 = no steering; >= 0 = index into SteeringBank
    float steer_alpha = 0.0f;  ///< 0.0 = off; [0, 1] for refusal projection; signed scalar for additive steering
    uint32_t flags = 0;        ///< kSteerProjectOut | kSteerAdditive | kModifierBypassMtp

    bool is_base() const { return lora_id < 0 && (steer_id < 0 || steer_alpha == 0.0f); }
};
static_assert(sizeof(SlotModifier) == 16, "SlotModifier must remain a 16-byte POD for device copies");

/// Canonical KV prefix / ConversationStore / DeltaNet snapshot isolation key.
/// Requests with different modifier keys must never share KV pages or recurrent checkpoints.
struct CacheModifierKey {
    int32_t lora_id = -1;
    int32_t steer_id = -1;
    int32_t alpha_milli = 0;   ///< Steering strength, quantized to 1e-3 buckets
    uint32_t steer_mode = 0;   ///< Masked to (kSteerProjectOut | kSteerAdditive)
    int32_t lora_milli = 1000; ///< This request's LoRA scale, quantized to 1e-3 buckets (1000 = the adapter's own)
    uint64_t transform_hash = 0; ///< 64-bit hash of sorted active (transform_name, canonical_config_json) pairs (0 = none)

    bool operator==(const CacheModifierKey& o) const = default;
};

/// `lora_milli`: the request's LoRA strength, which the adapter's meta does not hold (a slot's own scale).
CacheModifierKey make_cache_modifier_key(const SlotModifier& m, int32_t lora_milli = 1000, uint64_t transform_hash = 0);
uint64_t modifier_cache_hash(const CacheModifierKey& k);

/// The identity a parked conversation, its K/V pages and its DeltaNet snapshot are cached under: the model-wide
/// control-vector state (`cvec`, fixed set for cache-key compatibility) and the slot's modifier key.  Two requests
/// share any of them only when both agree, so a base conversation never hands its state to an abliterated,
/// thinking-steered or LoRA-modified one (or the other way around).
struct ConversationStateKey {
    bool cvec = true;
    CacheModifierKey mod{};

    bool is_base() const { return cvec && mod.lora_id < 0 && mod.steer_id < 0 && mod.transform_hash == 0; }
    bool operator==(const ConversationStateKey& o) const = default;
};

/// A stable 64-bit identity of `k` for a store keyed by a hash (0 for the base state, which keeps an older
/// store's keys valid).
uint64_t conversation_state_hash(const ConversationStateKey& k);

/// One named steering vector set (either a 500 KB refusal projector or a thinking-level CAA vector).
struct SteeringVectorSet {
    std::string name;
    uint32_t mode = kSteerProjectOut;
    int32_t n_layers = 0;
    int32_t hidden_size = 0;
    /// Row-major [n_layers, n_streams, n_points, hidden_size] float32 vectors: every non-zero [hidden_size] slice is
    /// unit-normalized when mode == kSteerProjectOut (unless keep_scale is set).  With n_streams == 1 and n_points == 1
    /// this is the [n_layers, hidden_size] layout a single-hook set has always used (byte for byte).
    std::vector<float> vectors;
    /// True when the loader already packed scaled directions (an abliteration basis with per-vector strength), so
    /// SteeringBank::register_set keeps their scale instead of L2-normalizing each slice.
    bool keep_scale = false;
    /// Hyper-connection streams the set holds a direction for: 1 = one direction shared by every stream, `hc` (4 on the
    /// models that hyper-connect their residual) = a direction per stream.  A model's streams beyond `n_streams` read
    /// direction 0, so a 1-stream set is what every single-hook model has always held.
    int32_t n_streams = 1;
    /// Residual hooks a layer has: 1 = the end of the layer (a model's post-FFN hook), 2 = post-attention (point 0) and
    /// post-FFN (point 1).  A 1-point set applies at the end-of-layer point whatever the model's hook count.
    int32_t n_points = 1;

    size_t bf16_vram_bytes() const { return vectors.size() * 2; }
};

/// VRAM-resident registry of lightweight steering / abliteration vectors (~500 KB-2 MB total).
class SteeringBank {
public:
    /// Registers a steering vector set and returns its stable steer_id (>= 0), or -1 on error.
    /// For kSteerProjectOut, each non-zero [hidden_size] slice (over every layer, stream and point) is L2-normalized,
    /// unless the set's keep_scale is true.
    int32_t register_set(SteeringVectorSet set, std::string& err);

    int32_t find_id(const std::string& name) const;
    const SteeringVectorSet* get(int32_t steer_id) const;
    size_t count() const { return sets_.size(); }
    size_t total_bf16_vram_bytes() const;

    /// Reference FP32 activation hook at the end of `layer` (a model's post-FFN hook: point 1), stream 0.
    bool apply_layer_f32(const SlotModifier& mod, int32_t layer, float* hidden, int32_t hidden_size) const;
    /// The same hook at one of the model's points: `point` 0 = post-attention, 1 = post-FFN (a 1-point set applies at
    /// point 1 only).  `stream` is the hyper-connection stream the row belongs to: a set with a direction per stream
    /// (`n_streams > 1`) is indexed by it, and a stream past the set's - a model whose streams it does not match - reads
    /// direction 0, exactly as the kernels do (`n_streams == hc ? stream : 0`).  The GPU kernels' reference: same mode
    /// resolution (the slot's flags first, the set's own mode otherwise) and the same arithmetic, in double for the dot.
    bool apply_point_f32(const SlotModifier& mod, int32_t layer, int32_t stream, int32_t point, float* hidden,
                         int32_t hidden_size) const;

private:
    std::vector<SteeringVectorSet> sets_;
    std::unordered_map<std::string, int32_t> name_to_id_;
};

/// One `--steering-profile NAME=PATH[:project|add]` entry: the name a request steers with, the file the vectors are read
/// from, and the default mode the file's own metadata may override.
struct SteeringProfileSpec {
    std::string name, path;
    uint32_t mode = kSteerProjectOut;
};

/// Parses one `--steering-profile` value into `out`: `NAME=PATH`, `NAME=PATH:project` or `NAME=PATH:add`, or a
/// comma-separated list of them (a value whose pieces all carry a `=` is split; a path with a comma in it stays one
/// entry).  False with `err` for a missing `=`/name/path or a mode other than project or add.
bool parse_steering_profile_specs(const std::string& text, std::vector<SteeringProfileSpec>& out, std::string& err);

class LoraPool;

/// One `--lora-adapter NAME=PATH` entry: the name a request names with `lora=NAME` and the adapter on disk.
struct LoraAdapterSpec {
    std::string name, path;
};

/// Parses one `--lora-adapter` value into `out`: `NAME=DIR` or `NAME=FILE.moenglor`, or a comma-separated list of them
/// (a value whose pieces all carry a `=` is split; a path with a comma in it stays one entry).
bool parse_lora_adapter_specs(const std::string& text, std::vector<LoraAdapterSpec>& out, std::string& err);

/// Reads a Hugging Face PEFT LoRA adapter directory (`adapter_config.json` + `adapter_model.safetensors`) into `pool`.
/// `name` is the name the adapter is registered under (when empty, `adapter_config.json`'s `adapter_name` or the
/// directory name is used).  Module names are normalized to `model.layers.<L>.<proj>` canonical names and validated by
/// the v1 target guard.  Nothing is registered on failure.
bool lora_pool_load_peft(const std::string& dir, const std::string& name, LoraPool& pool, std::string& err);

/// Loads an adapter from a PEFT directory or a legacy `MOENGLOR` container file.  `name` overrides the single
/// adapter's name when non-empty.
bool lora_pool_load_file(const std::string& path, const std::string& name, LoraPool& pool, std::string& err);

/// Normalizes a Hugging Face / PEFT module name to the engine's canonical `model.layers.<L>.<proj>` name.  Exposed for
/// the loader and tests; false with `err` for a name that is not a recognized layer projection.
bool normalize_lora_module_name(const std::string& raw, std::string& canonical, std::string& err);

/// Optional GGUF control-vector loader, registered by the artifact translation unit (src/artifact/steering_gguf.cpp)
/// when it is linked; the core profile loader calls it for a GGUF file and otherwise reports that the reader is absent.
using SteeringProfileGgufLoader = bool (*)(const std::string& path, int32_t model_layers, int32_t model_hidden,
                                           const std::string& name, uint32_t mode, SteeringVectorSet& out,
                                           std::string& err);

namespace detail {
inline SteeringProfileGgufLoader& steering_profile_gguf_loader_slot() noexcept {
    static SteeringProfileGgufLoader loader = nullptr;
    return loader;
}
}  // namespace detail

/// Registers the optional GGUF control-vector loader (the artifact TU's static initializer does this).
inline void register_steering_profile_gguf_loader(SteeringProfileGgufLoader loader) noexcept {
    detail::steering_profile_gguf_loader_slot() = loader;
}
inline SteeringProfileGgufLoader steering_profile_gguf_loader() noexcept {
    return detail::steering_profile_gguf_loader_slot();
}

/// Reads one steering profile file into `out` (name, mode and the [n_layers, n_streams, n_points, hidden_size] layout
/// above) and returns false with `err` when the file is malformed or does not fit the model.  Three formats:
///   * the raw Hy4 direction table: int32 L, S, P, D then L * S * P * D float32 (16 + L*S*P*D*4 bytes).  A table with one
///     layer more than the model (a 1-based layer index whose slice 0 is all zeros) is shifted down onto the model's
///     layers 0..n_layers-1.
///   * a llama.cpp control-vector GGUF (`general.architecture == "controlvector"`, `direction.<l>` f32 tensors, l >= 1):
///     one hook point, one stream, direction.l on the model's layer l, layer 0 left empty as llama.cpp does (read
///     through the loader registered by the artifact translation unit when it is linked).
///   * the extractor's `moengine-steering-bank` .safetensors (`steer.<name>.vectors` [n_layers, hidden] BF16/F16/F32 plus
///     `name`, `mode`, `n_layers`, `hidden_size`, `format` metadata; tools/extract_modifiers.py) or OpenUncensored's
///     abliteration file (`B.<block>` [hidden, rank] bases plus optional `s.<block>` [rank] strengths, packed as a
///     [n_layers, 1, rank, hidden] set with column k scaled by sqrt(s[k])).
/// `default_mode` is the mode a file without one of its own gets (`--steering-profile`'s `project`/`add`).
bool load_steering_profile_file(const std::string& path, const std::string& name, uint32_t default_mode,
                                int32_t model_n_layers, int32_t model_hidden, SteeringVectorSet& out, std::string& err);

/// Module-scope guard for v1 Multi-LoRA:
/// Accepts dense attention (q/k/v/o_proj), shared MLP, and Engram/PLE per-layer projections.
/// Rejects raw N-gram hash tables (per_layer_token_embd) and routed MoE experts (experts.<id>.)
/// so the 20.5 GB N-gram table and hybrid CPU+GPU expert tier remain 100% frozen and shared.
bool is_v1_supported_lora_target(const std::string& module_name, std::string* reason = nullptr);

struct LoraAdapterMeta {
    std::string name;
    int32_t rank = 0;
    float alpha = 1.0f;
    uint64_t vram_bytes = 0;
    std::vector<std::string> target_modules;
};

/// One adapter's factors for one module: A [rank, in_dim] and B [out_dim, rank] float32 row-major, so the
/// module's finetuned weight is `W + (alpha / rank) B A`.
struct LoraTensor {
    std::string module;
    int32_t rank = 0, in_dim = 0, out_dim = 0;
    std::vector<float> a, b;
};

/// The VRAM an adapter's factors take resident (bf16, as the pool keeps them).
uint64_t lora_tensor_vram_bytes(const std::vector<LoraTensor>& tensors);

class LoraPool;

/// Checks one adapter's factors against the v1 scope and its rank (finite, extents, allowed targets).
bool validate_lora_factors(int32_t rank, const std::vector<LoraTensor>& tensors, std::string& err);

/// A legacy LoRA container, little-endian throughout:
///
///   magic "MOENGLOR" (8) | u32 version = 1 | u32 n_adapters | u64 blob_bytes
///   per adapter: u16 name_len | name | u32 rank | f32 alpha | u32 n_modules
///     per module: u16 module_len | module | u32 in_dim | u32 out_dim | u32 rank | u32 flags
///                 | u64 a_off | u64 b_off
///   blob: float32 A [rank, in_dim] then B [out_dim, rank] per module, zero padded to 16 bytes
///
/// Reads one container into `pool`; false with `err` on a malformed or out-of-scope file, and nothing is
/// registered then.  It is the tool's VRAM-bounded load path: one length-prefixed table and one float32 plane,
/// no JSON and no decompression at load time.
bool lora_pool_load(const uint8_t* data, size_t bytes, LoraPool& pool, std::string& err);
/// As `lora_pool_load`, with `name_override` renaming the container's single adapter (empty: keep its own name).
bool lora_pool_load_named(const uint8_t* data, size_t bytes, LoraPool& pool, const std::string& name_override,
                          std::string& err);

/// Bounded-VRAM Multi-LoRA pool with active-pinning LRU eviction and per-adapter MTP acceptance tracking.
class LoraPool {
public:
    explicit LoraPool(uint64_t vram_budget_bytes = 512ull << 20, float mtp_bypass_threshold = 0.50f);

    /// Registers adapter metadata (validates all target_modules against v1 scope guard).
    /// Returns stable lora_id >= 0, or -1 on error.
    int32_t register_adapter(const LoraAdapterMeta& meta, std::string& err);
    int32_t find_id(const std::string& name) const;
    size_t adapter_count() const { return entries_.size(); }

    /// Ensures adapter is resident in VRAM (evicting idle LRU adapters if needed) and increments active pin count.
    bool acquire(int32_t lora_id, std::string& err);
    /// Decrements active pin count (adapter stays resident in VRAM until evicted by LRU).
    void release(int32_t lora_id);

    /// Updates rolling EMA MTP acceptance rate for this adapter.
    void record_mtp_window(int32_t lora_id, int accepted, int drafted);
    /// True when the adapter's rolling MTP acceptance has dropped below mtp_bypass_threshold after warmup.
    bool should_bypass_mtp(int32_t lora_id) const;

    bool is_resident(int32_t lora_id) const;
    int active_pins(int32_t lora_id) const;
    uint64_t resident_vram_bytes() const { return resident_bytes_; }
    uint64_t vram_budget_bytes() const { return vram_budget_bytes_; }

    /// Attaches the adapter's low-rank factors: every module must be in the v1 scope and match `rank`, and the
    /// factors must be finite.  The adapter's vram_bytes becomes what they take resident, so attach before acquire.
    bool attach_tensors(int32_t lora_id, std::vector<LoraTensor> tensors, std::string& err);
    const std::vector<LoraTensor>* tensors(int32_t lora_id) const;
    /// The adapter's metadata (rank, alpha, name), or null for an invalid id.
    const LoraAdapterMeta* meta(int32_t lora_id) const;
    /// `alpha / rank`, the adapter's own scaling folded into every delta.
    float adapter_scale(int32_t lora_id) const;
    /// The index of `module` among the adapter's factors, or -1 (a slot's LoRA delta selects it once per module).
    int32_t module_index(int32_t lora_id, const std::string& module) const;
    /// y[0..out_dim) += scale * B (A x), float32: the reference the device delta kernel is checked against.
    bool delta_f32(int32_t lora_id, int32_t module, const float* x, float* y, float scale = 1.0f) const;
    /// Bumped whenever an adapter's factors change, so a device mirror knows to upload again.
    uint64_t tensor_epoch() const { return tensor_epoch_; }

private:
    struct Entry {
        LoraAdapterMeta meta;
        bool resident = false;
        int active_pins = 0;
        uint64_t last_use_tick = 0;
        float mtp_ema = 1.0f;
        int mtp_windows = 0;
        std::vector<LoraTensor> tensors;
    };

    uint64_t vram_budget_bytes_ = 512ull << 20;
    float mtp_bypass_threshold_ = 0.50f;
    uint64_t resident_bytes_ = 0;
    uint64_t tick_ = 0;
    uint64_t tensor_epoch_ = 0;
    std::vector<Entry> entries_;
    std::unordered_map<std::string, int32_t> name_to_id_;
};

/// Fixed-capacity batch table mirrored to a static GPU buffer for CUDA graph compatibility.  The buffer is a
/// contiguous 16-byte-per-slot block, so a batch window uploads it in one small copy and a captured graph reads
/// whichever slots the window runs: changing a slot's modifier never touches the graph.
class ModifierTable {
public:
    explicit ModifierTable(int32_t max_slots = 32);

    bool set_slot(int32_t slot, SlotModifier mod);
    void clear_slot(int32_t slot);
    /// Rebinds every slot at once (a request handed a slot): false when any slot is out of range.
    bool set_all(const std::vector<SlotModifier>& mods);
    const SlotModifier& slot(int32_t slot) const;
    const std::vector<SlotModifier>& raw() const { return slots_; }
    int32_t capacity() const { return static_cast<int32_t>(slots_.size()); }
    size_t bytes() const { return slots_.size() * sizeof(SlotModifier); }

    /// Changed since the device mirror last took a copy.
    bool dirty() const { return dirty_; }
    void mark_uploaded() { dirty_ = false; }

    bool has_any_active_lora() const;
    bool has_any_active_steering() const;
    /// Any slot that does not run the stock model (a window of base slots skips the modifier kernels).
    bool has_any_active() const { return has_any_active_lora() || has_any_active_steering(); }

private:
    std::vector<SlotModifier> slots_;
    bool dirty_ = true;
};

}  // namespace moengine::core
