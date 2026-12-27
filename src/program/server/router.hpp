// src/program/server/router.hpp - Multi-model router, SLEEP/WAKE RAM parking, and RAM guard (Issue #202 Stage 5).
#pragma once

#include "arbitrator.hpp"
#include "config.hpp"
#include "engine_client.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace moengine::program::serve_cpp {

struct ResolvedModifier {
    std::string steering_profile;
    double steering_alpha = 0.0;
    std::string lora_adapter;
    double lora_scale = 1.0;
};

struct ModelStatusRow {
    std::string id;
    std::string model_path;
    std::vector<std::string> aliases;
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

/// Multi-model supervisor managing 1..N models with atomic model swaps, LRU RAM parking (`SLEEP`/`WAKE`),
/// KV-last `CACHE TRIM` reclamation, and a background RAM guard honoring `--ram-utilization` / `--model-cache-mib`.
/// Also supports wrapping a single externally-owned `EngineClient` for backwards-compatible unit tests.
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

    /// Starts/stops the background RAM guard thread (`guard_once()` every 2s).
    void start_ram_guard();
    void stop_ram_guard();

    /// Single RAM-guard tick: batch-safe `CACHE TRIM` on idle active model first, then LRU parked-model eviction
    /// only below `evict_floor` (preserving the 2 GiB buffer when `ram_floor_mib > 3072`).
    void guard_once();

    /// Overrides host available-RAM reader (used by deterministic unit tests).
    void set_avail_ram_fn(std::function<int64_t()> fn);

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

private:
    struct Entry {
        ModelEntryConfig cfg;
        std::unique_ptr<EngineClient> owned;
        EngineClient* ptr = nullptr;
        bool parked = false;
        int64_t parked_mib = 0;
        uint64_t last_used_seq = 0;
        double last_used_ts = 0.0;
    };

    int find_index_locked(const std::string& name, ResolvedModifier* out_modifier = nullptr) const;
    int64_t query_avail_ram_mib() const;
    bool park_or_unload_locked(Entry& e);
    void evict_lru_parked_locked(int64_t needed_free_mib, int64_t budget_cap_mib, int exclude_idx);
    void recompute_active_cache_budget_locked();
    EngineStartOptions build_start_opts(const ModelEntryConfig& m) const;

    bool external_mode_ = false;
    ServeConfig cfg_;
    mutable std::mutex mu_;
    std::vector<Entry> entries_;
    int active_idx_ = 0;
    uint64_t use_seq_ = 1;
    GlobalMemoryArbitrator arbitrator_{15.0};
    std::atomic<uint64_t> arbitrator_evictions_{0};
    std::function<int64_t()> avail_ram_fn_;

    std::atomic<bool> guard_running_{false};
    std::thread guard_thread_;
};

}  // namespace moengine::program::serve_cpp
