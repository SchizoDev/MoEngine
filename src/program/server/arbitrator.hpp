// src/program/server/arbitrator.hpp - Priority-Weighted GDSF Memory Arbitrator (Issue #202 Stage 7).
// Native priority-weighted arbitration; strict read-only SSD invariant (zero SSD writes).
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace moengine::program::serve_cpp {

enum class ObjectKind {
    ExpertVramSlab,
    WeightVramSlab,
    WeightRamSlab,
    KvVram,
    KvRam,
    KvPeerRam,
};

enum class EvictionOp {
    DropWeightSlab,    // Unmap VRAM/RAM copy; 0 SSD writes
    ParkKvToRam,       // VRAM -> local host RAM; 0 SSD writes
    SpillKvToPeerRam,  // Local RAM -> peer RAM; 0 SSD writes
    EvictKv,           // Discard KV cache permanently; 0 SSD writes
};

struct ArbitratorModelSpec {
    std::string model_id;
    double priority = 50.0;
    double decay_tau_s = 3600.0;
    double default_prefill_tps = 2000.0;
};

struct ResidentObject {
    std::string obj_id;
    std::string model_id;
    ObjectKind kind = ObjectKind::WeightRamSlab;
    std::string node_id = "local";
    int64_t bytes_used = 0;
    double last_access_ts = 0.0;
    bool pinned = false;
    int64_t tokens = 0;
    double measured_prompt_ms = 0.0;   // <= 0 if unset
    double restore_bw_gbps = 0.0;      // <= 0 uses hardware defaults
};

struct EvictionAction {
    EvictionOp op = EvictionOp::DropWeightSlab;
    ResidentObject obj;
    double value_density = 0.0;
    double recompute_cost_s = 0.0;
    std::string target_node_id;
};

/// Per-model length-bucketed EMA of prefill tokens/sec.
class PrefillRateTracker {
public:
    explicit PrefillRateTracker(double alpha = 0.25) : alpha_(alpha) {}

    static int bucket_of(int64_t tokens);
    void observe(const std::string& model_id, int64_t tokens, double prompt_ms);
    double estimate_tps(const std::string& model_id, int64_t tokens, double fallback_tps) const;

private:
    double alpha_ = 0.25;
    std::map<std::pair<std::string, int>, double> ema_;
};

/// Cost-aware Priority-Weighted GDSF eviction arbitrator:
///   V_i = (W_prio(model) * C_i * exp(-dt / tau)) / (S_i / GiB)
/// Strictly enforces zero SSD writes: weights drop/unmap first before KV caches are parked or evicted.
class GlobalMemoryArbitrator {
public:
    static constexpr double kDefaultPcieGbps = 40.0;
    static constexpr double kDefaultNvmeReadGbps = 6.0;

    explicit GlobalMemoryArbitrator(double cooldown_s = 15.0) : cooldown_s_(cooldown_s < 0.0 ? 0.0 : cooldown_s) {}

    void set_model_spec(const ArbitratorModelSpec& spec);
    ArbitratorModelSpec spec_of(const std::string& model_id) const;
    PrefillRateTracker& rates() { return rates_; }
    const PrefillRateTracker& rates() const { return rates_; }

    double recompute_cost_s(const ResidentObject& obj) const;
    double retention_value_density(const ResidentObject& obj, double now_s) const;

    std::vector<EvictionAction> plan_evictions(
        const std::vector<ResidentObject>& objects,
        int64_t target_free_bytes,
        double now_s,
        bool allow_cooldown_override = false,
        const std::map<std::string, std::pair<std::string, int64_t>>& peer_ram_targets = {}) const;

private:
    double cooldown_s_ = 15.0;
    std::map<std::string, ArbitratorModelSpec> models_;
    PrefillRateTracker rates_;
};

}  // namespace moengine::program::serve_cpp
