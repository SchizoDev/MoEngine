// include/moengine/core/elastic_expert_cache.hpp - Shared elastic VMM VRAM cache for routed MoE experts.
#pragma once

#include "moengine/core/elastic_array.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace moengine::core {

/// Fixed VMM extent step (32 MiB) used for chunked growth and extent-aligned trim in elastic expert caches.
inline constexpr uint64_t kElasticExpertExtentStep = 32ull << 20;

/// Grows an ElasticArray in fixed `extent_step` chunks so future KV/staging lends can unmap individual extents
/// instead of trapping gigabytes behind one indivisible extent.
bool ensure_chunked_vram(ElasticArray& arr, uint64_t target_bytes, uint64_t keep_free, std::string& err,
                         uint64_t extent_step = kElasticExpertExtentStep);

/// Distributes `total` slots across layers proportionally to `weights` within `[lo, hi]` per layer.
std::vector<int> weighted_layer_slots(int total, const std::vector<float>& weights, int lo, int hi);

/// Configuration for `ElasticExpertCache::init` (use C++20 designated initializers).
struct ElasticExpertCacheConfig {
    uint8_t* vram_base = nullptr;
    uint64_t blob_bytes = 0;
    int max_slots = 0;
    int min_slots = 0;
    int num_moe_layers = 0;
    int num_experts = 0;
    uint64_t extent_step = kElasticExpertExtentStep;
    uint8_t max_slot_ref = 15;
    uint8_t fetch_initial_ref = 2;
    int victim_half_life = 256;
    int admit_margin = 2;
    bool allocate_device_table = false;
    bool full_ref_scan = false;
    bool track_shed_keys = true;
};

/// Shared second-chance clock + frequency-gated elastic VRAM cache for routed MoE expert blobs.
///
/// Enforces:
/// - Chunked VMM growth (`ensure_chunked_vram`) in both startup and `regrow()`.
/// - Automatic drain callback (`set_drain_hook`) before shrink, drain, regrow, region lend, or destruction.
/// - Extent-aligned `shrink_by_bytes()` honoring `min_slots` (`--expert-cache-min-gib`) unless explicitly overridden.
/// - Zero-sync device residency table (`d_expert_table`), read-only `peek_raw()`, and `sample_expert_map()` (`XMAP`).
class ElasticExpertCache {
public:
    static constexpr uint64_t kEmptySlot = UINT64_MAX;
    using DrainHook = std::function<void()>;
    using CopyFn = std::function<void(void* dst, const void* src, size_t bytes, void* stream)>;

    ElasticExpertCache() = default;
    ~ElasticExpertCache();

    ElasticExpertCache(const ElasticExpertCache&) = delete;
    ElasticExpertCache& operator=(const ElasticExpertCache&) = delete;

    /// Initializes cache metadata for `cfg`. Does not allocate the backing `ElasticArray`.
    void init(const ElasticExpertCacheConfig& cfg);

    /// Registers a drain callback (e.g. `wait_dma_host(); wait_compute_read();`) called before any shrink, drain,
    /// regrow, region lend, or destruction.
    void set_drain_hook(DrainHook hook) { drain_hook_ = std::move(hook); }

    /// Overrides the blob copy routine (defaults to `cudaMemcpyAsync(..., cudaMemcpyHostToDevice, stream)`).
    void set_copy_fn(CopyFn fn) { copy_fn_ = std::move(fn); }

    /// Allocates or synchronizes the flat `[num_moe_layers * num_experts]` device pointer table.
    void init_device_table(int n_moe, int n_exp);
    void free_device_table();
    void sync_device_table(void* stream);

    void begin_step() { ++promo_step_; }

    /// O(1) recency/frequency refresh for GPU-side hits reported via a doorbell.
    void touch_hit(int moe_idx, int expert_id, int count = 1, bool count_hits = true);

    /// Non-evicting residency lookup; optionally updates hit stats and routing heat.
    const uint8_t* peek(int moe_idx, int expert_id, bool count_stats = true);

    /// Read-only device pointer lookup for prefill zero-copy (mutates no stats, heat, or refcounts).
    const uint8_t* peek_raw(int moe_idx, int expert_id) const;

    uint16_t heat(int moe_idx, int expert_id) const;
    uint16_t note_miss(int moe_idx, int expert_id);
    uint16_t note_fetch(int moe_idx, int expert_id);

    /// Advances the token decay counter and halves `expert_freq` every `victim_half_life` tokens.
    void note_tokens(int64_t tokens);
    void reset_usage();
    void reset_stats();

    /// Looks up or streams `(moe_idx, expert_id)` into a slot on `stream`.
    /// `protect_from_layer` pins slots of any layer `>= protect_from_layer`; `protect_layer` (>= 0) pins that layer.
    /// `allow_evict = false` populates empty slots only without evicting warm experts.
    const uint8_t* fetch(int moe_idx, int expert_id, const uint8_t* host_arena, uint64_t layer_bytes, void* stream,
                         bool count_stats = true, int protect_from_layer = 0x7fffffff, int protect_layer = -1,
                         bool allow_evict = true);

    /// Frequency-gated promotion: admits `(moe_idx, expert_id)` only if its heat exceeds the victim by `admit_margin`.
    bool promote(int moe_idx, int expert_id, const uint8_t* host_arena, uint64_t layer_bytes, void* stream,
                 int protect_layer = -1, bool protect_from_layer = false);

    /// Sheds tail slots for `need_bytes` (extent-aligned when possible) and trims `backing`.
    /// Honors `min_slots` unless `allow_below_min` is true. Invokes `drain_hook` first.
    bool shrink_by_bytes(uint64_t need_bytes, ElasticArray& backing, bool allow_below_min = false);

    /// Releases all active slots and trims `backing` to 0 (for SLEEP). Invokes `drain_hook` first.
    void drain_all(ElasticArray& backing);

    /// Maps slots back toward `max_slots` in `extent_step` chunks while keeping `keep_free` bytes free.
    void regrow(ElasticArray& backing, uint64_t keep_free);

    /// Re-populates keys recorded by `shrink_by_bytes()` into newly empty active slots.
    int restore_shed(const uint8_t* host_arena, uint64_t layer_bytes, void* stream);

    /// Borrows tail slots as a 256-byte-aligned device workspace (invalidates their metadata without unmapping).
    bool lend_region(uint64_t bytes, uint8_t*& base, int& slots);

    /// Returns slots previously borrowed by `lend_region()`.
    void return_region(int slots);

    /// Pre-warms slots from a ranked `.prof` file using weighted per-layer slot shares.
    bool prewarm_profile(const std::string& profile_path, const std::vector<float>& layer_weights,
                         int num_experts_per_tok, const uint8_t* host_arena, uint64_t layer_bytes, void* stream,
                         int& placed, std::string& err);

    /// Pre-warms slots in round-robin expert-ID order when no profile is supplied.
    int prewarm_default(const uint8_t* host_arena, uint64_t layer_bytes, void* stream);

    /// Samples up to `max_samples` cells for `XMAP` telemetry (`0 = VRAM, 2 = RAM`) and resets routed deltas.
    bool sample_expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed,
                           size_t max_samples = 240);

    /// Exports exact per-expert VRAM residency (`1 = resident, 0 = RAM`) and frequency heat for `.prof` saving.
    bool snapshot_learned_state(std::vector<uint8_t>& resident, std::vector<double>& heat) const;

    /// Whole `extent_step`-aligned bytes releasable above `min_slots`.
    uint64_t releasable_bytes(uint64_t backed_bytes) const;

    // Accessors
    uint8_t* vram_base() const { return vram_base_; }
    uint64_t blob_bytes() const { return blob_bytes_; }
    uint64_t extent_step() const { return extent_step_; }
    int max_slots() const { return max_slots_; }
    int active_slots() const { return active_slots_; }
    int min_slots() const { return min_slots_; }
    int resident_slots() const { return resident_count_; }
    int num_moe_layers() const { return num_moe_layers_; }
    int num_experts() const { return num_experts_; }
    int64_t total_experts() const { return static_cast<int64_t>(num_moe_layers_) * static_cast<int64_t>(num_experts_); }
    bool is_full() const { return active_slots_ > 0 && resident_count_ >= active_slots_; }
    bool all_resident() const {
        return active_slots_ > 0 && num_moe_layers_ > 0 && num_experts_ > 0 &&
               static_cast<int64_t>(resident_count_) >= total_experts();
    }

    const uint8_t** d_expert_table() const { return d_expert_table_; }
    const void** d_expert_table_void() const { return reinterpret_cast<const void**>(d_expert_table_); }
    bool table_dirty() const { return table_dirty_; }

    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t dma_loads = 0;
    uint64_t fetched = 0;
    uint64_t decay_tokens = 0;

private:
    void invoke_drain();
    void copy_blob(void* dst, const void* src, size_t bytes, void* stream);
    void clear_slot(int slot, bool record_shed);
    bool valid_coord(int moe_idx, int expert_id) const {
        return moe_idx >= 0 && moe_idx < num_moe_layers_ && expert_id >= 0 && expert_id < num_experts_;
    }
    size_t flat_index(int moe_idx, int expert_id) const {
        return static_cast<size_t>(moe_idx) * static_cast<size_t>(num_experts_) + static_cast<size_t>(expert_id);
    }

    uint8_t* vram_base_ = nullptr;
    uint64_t blob_bytes_ = 0;
    uint64_t extent_step_ = kElasticExpertExtentStep;
    int max_slots_ = 0;
    int active_slots_ = 0;
    int min_slots_ = 0;
    int clock_hand_ = 0;
    int resident_count_ = 0;
    int num_moe_layers_ = 0;
    int num_experts_ = 0;
    uint8_t max_slot_ref_ = 15;
    uint8_t fetch_initial_ref_ = 2;
    int victim_half_life_ = 256;
    int admit_margin_ = 2;
    bool full_ref_scan_ = false;
    bool track_shed_keys_ = true;

    std::vector<uint64_t> slot_key_;
    std::vector<uint8_t> slot_ref_;
    std::vector<uint64_t> slot_promo_step_;
    std::vector<int32_t> expert_to_slot_;
    std::vector<uint16_t> expert_freq_;
    std::vector<uint32_t> routed_delta_;
    std::vector<uint64_t> shed_keys_;
    std::vector<const uint8_t*> h_expert_table_;
    const uint8_t** d_expert_table_ = nullptr;
    bool table_dirty_ = false;
    uint64_t promo_step_ = 0;

    DrainHook drain_hook_;
    CopyFn copy_fn_;
};

}  // namespace moengine::core
