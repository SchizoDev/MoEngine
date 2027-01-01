// src/program/server/router.hpp - Multi-model router, SLEEP/WAKE RAM parking, and RAM guard (Issue #202 Stage 5).
#pragma once

#include "arbitrator.hpp"
#include "config.hpp"
#include "engine_client.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace moengine::program::serve_cpp {

enum class AcquireStatus {
    Ok,
    NotFound,
    InvalidTag,
    Busy,
    Unavailable,
};

struct ResolvedModifier {
    std::string steering_profile;
    double steering_alpha = 0.0;
    std::string lora_adapter;
    double lora_scale = 1.0;
};

struct ModelStatusRow {
    std::string id;
    std::string base_model;
    std::string model_path;
    std::vector<std::string> aliases;
    std::vector<std::string> modifiers;
    std::optional<bool> lossy;
    std::string effect_summary;
    bool active = false;
    bool loaded = false;
    bool asleep = false;
    bool park_enabled = true;
    int64_t parked_mib = 0;
    int64_t context = 0;
    int batch_slots = 1;
    int active_slots = 0;
    std::string dialect;
};

class ModelRouter;

/// RAII lease pinning an active model entry across an entire HTTP request lifecycle (prompt render, vision `ENC`,
/// and `generate()`), preventing concurrent swaps or unloads from pulling the engine out from under the handler.
class ModelLease {
public:
    ModelLease() = default;
    ~ModelLease();

    ModelLease(const ModelLease&) = delete;
    ModelLease& operator=(const ModelLease&) = delete;

    ModelLease(ModelLease&& other) noexcept;
    ModelLease& operator=(ModelLease&& other) noexcept;

    void release();

    EngineClient* engine() const { return engine_; }
    const ResolvedModifier& modifier() const { return modifier_; }
    explicit operator bool() const { return engine_ != nullptr; }

private:
    friend class ModelRouter;
    ModelLease(ModelRouter* router, int idx, EngineClient* engine, ResolvedModifier modifier)
        : router_(router), idx_(idx), engine_(engine), modifier_(std::move(modifier)) {}

    ModelRouter* router_ = nullptr;
    int idx_ = -1;
    EngineClient* engine_ = nullptr;
    ResolvedModifier modifier_;
};

/// Multi-model supervisor managing 1..N models with atomic model swaps, bounded swap drain, LRU RAM parking
/// (`SLEEP`/`WAKE`), KV-last `CACHE TRIM` reclamation, and a background RAM guard honoring `--ram-utilization` /
/// `--model-cache-mib`. Also supports wrapping a single externally-owned `EngineClient` for unit tests.
class ModelRouter {
public:
    /// Wraps one externally-owned `EngineClient` (non-owning single-model mode).
    explicit ModelRouter(EngineClient& external_engine);

    /// Owns 1..N `EngineClient` instances configured by `ServeConfig`.
    explicit ModelRouter(ServeConfig cfg);

    ~ModelRouter();

    ModelRouter(const ModelRouter&) = delete;
    ModelRouter& operator=(const ModelRouter&) = delete;

    /// Starts the default (first) model in multi-model mode (no-op in external single-model mode).
    bool start_default(std::string& err);

    /// Stops background RAM guard and all owned engines cleanly.
    void stop_all();

    /// Starts/stops the background RAM guard thread (`guard_once()` every 500ms).
    void start_ram_guard();
    void stop_ram_guard();

    /// Single RAM-guard tick: batch-safe `CACHE TRIM` on idle active model first, then LRU parked-model eviction
    /// below `evict_floor` (immediate at `ram_floor_mib` while active model is busy so long prefills cannot OOM).
    void guard_once();

    /// Overrides host available-RAM reader (used by deterministic unit tests).
    void set_avail_ram_fn(std::function<int64_t()> fn);

    /// Acquires an RAII `ModelLease` for `requested_model` (empty = active or default model), performing a bounded-drain
    /// model swap if needed and pinning the engine against concurrent swaps until the lease is destroyed.
    bool acquire_model(const std::string& requested_model, ModelLease& out_lease, std::string& out_err,
                       AcquireStatus* out_status = nullptr);
    /// Resolves any configured model, alias, or composable variant tag into a status row (for `/v1/models/{id}`).
    bool resolve_variant_row(const std::string& requested_model, ModelStatusRow& out_row) const;

    /// Activates `requested_model` (empty = active or default model), parking/unloading any outgoing active model
    /// and waking/loading the incoming model. Sets `*out_engine` (and optional `*out_modifier` for steering/LoRA aliases).
    bool activate_model(const std::string& requested_model, EngineClient*& out_engine, std::string& out_err,
                        ResolvedModifier* out_modifier = nullptr);

    /// Looks up a configured model without triggering a swap (nullptr if unknown).
    EngineClient* find_engine(const std::string& requested_model) const;

    /// Returns the currently active (or first) engine.
    EngineClient* active_engine() const;

    /// Explicit lifecycle controls targeting a named model (or active model when empty).
    bool load_model(const std::string& name, std::string& out_err);
    bool unload_model(const std::string& name, std::string& out_err);
    bool sleep_model(const std::string& name, int64_t ram_keep_mib, std::map<std::string, std::string>& out_kv,
                     std::string& out_err);
    bool wake_model(const std::string& name, std::map<std::string, std::string>& out_kv, std::string& out_err);

    std::vector<ModelStatusRow> list_models() const;
    size_t model_count() const;
    size_t parked_count() const;
    uint64_t arbitrator_evictions() const { return arbitrator_evictions_.load(); }
    bool any_alive_or_unloaded() const;
    /// True while the HTTP supervisor should stay alive: always true in multi-model mode (so a failed swap or child
    /// crash never force-exits the server), and `any_alive_or_unloaded() || swapping` in single-model mode.
    bool should_keep_running() const;

private:
    friend class ModelLease;

    struct Entry {
        ModelEntryConfig cfg;
        std::unique_ptr<EngineClient> owned;
        EngineClient* ptr = nullptr;
        int group_id = -1;            ///< SharedEngineGroup id (entries sharing model_path + canonical base args)
        int group_owner_idx = -1;     ///< Entry index that owns the shared `EngineClient`
        uint64_t transform_hash = 0;  ///< Canonical hash of transform args (0 = base)
        std::string switch_payload_json;  ///< Pre-built JSON payload for `SWITCH_TRANSFORM`
        bool parked = false;
        int64_t parked_mib = 0;
        int64_t last_known_ram_mib = 0;
        uint64_t last_used_seq = 0;
        double last_used_ts = 0.0;
        int in_flight_leases = 0;
        mutable std::optional<bool> cached_lossy;
        mutable std::string cached_effect_summary;
    };

    void release_lease(int idx);
    int find_index_locked(const std::string& name, ResolvedModifier* out_modifier = nullptr,
                          std::string* out_tag_err = nullptr) const;
    ModelStatusRow build_status_row_locked(size_t idx, const std::string& variant_id,
                                           const ResolvedModifier* mod = nullptr) const;
    int64_t query_avail_ram_mib() const;
    bool activate_or_acquire(const std::string& requested_model, bool take_lease, ModelLease* out_lease,
                             EngineClient*& out_engine, std::string& out_err, ResolvedModifier* out_modifier,
                             AcquireStatus* out_status = nullptr);
    bool park_or_unload_swap_locked(int idx, std::string& out_err);
    void evict_lru_parked_swap_locked(int64_t needed_free_mib, int64_t budget_cap_mib, int exclude_idx);
    bool recompute_active_cache_budget_swap_locked();
    size_t reap_dead_parked_locked();
    EngineStartOptions build_start_opts(const ModelEntryConfig& m) const;

    bool external_mode_ = false;
    ServeConfig cfg_;

    // Lock hierarchy: always acquire `swap_mu_` BEFORE `mu_` when both are needed.
    // `mu_` protects fast metadata and lease counts; NEVER hold `mu_` across blocking child IPC.
    mutable std::mutex swap_mu_;
    mutable std::mutex mu_;
    std::condition_variable lease_cv_;
    bool swapping_ = false;

    std::vector<Entry> entries_;
    int active_idx_ = 0;
    uint64_t use_seq_ = 1;
    GlobalMemoryArbitrator arbitrator_{15.0};
    std::atomic<uint64_t> arbitrator_evictions_{0};
    std::function<int64_t()> avail_ram_fn_;

    std::atomic<bool> budget_recompute_pending_{false};
    std::atomic<bool> guard_running_{false};
    std::thread guard_thread_;
};

}  // namespace moengine::program::serve_cpp
