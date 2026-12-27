// src/program/server/arbitrator.cpp - Priority-Weighted GDSF Memory Arbitrator implementation.
#include "arbitrator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace moengine::program::serve_cpp {

namespace {
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
}

int PrefillRateTracker::bucket_of(int64_t tokens) {
    if (tokens <= 4096) return 0;
    if (tokens <= 32768) return 1;
    if (tokens <= 131072) return 2;
    return 3;
}

void PrefillRateTracker::observe(const std::string& model_id, int64_t tokens, double prompt_ms) {
    if (tokens <= 0 || prompt_ms <= 0.0) return;
    const double tps = static_cast<double>(tokens) / (prompt_ms / 1000.0);
    const auto key = std::make_pair(model_id, bucket_of(tokens));
    const auto it = ema_.find(key);
    if (it == ema_.end()) {
        ema_[key] = tps;
    } else {
        it->second = alpha_ * tps + (1.0 - alpha_) * it->second;
    }
}

double PrefillRateTracker::estimate_tps(const std::string& model_id, int64_t tokens, double fallback_tps) const {
    const auto key = std::make_pair(model_id, bucket_of(tokens));
    if (const auto it = ema_.find(key); it != ema_.end()) return it->second;
    double sum = 0.0;
    int count = 0;
    for (const auto& [k, v] : ema_) {
        if (k.first == model_id) {
            sum += v;
            ++count;
        }
    }
    if (count > 0) return sum / static_cast<double>(count);
    return std::max(1.0, fallback_tps);
}

void GlobalMemoryArbitrator::set_model_spec(const ArbitratorModelSpec& spec) {
    models_[spec.model_id] = spec;
}

ArbitratorModelSpec GlobalMemoryArbitrator::spec_of(const std::string& model_id) const {
    if (const auto it = models_.find(model_id); it != models_.end()) return it->second;
    ArbitratorModelSpec def;
    def.model_id = model_id;
    return def;
}

double GlobalMemoryArbitrator::recompute_cost_s(const ResidentObject& obj) const {
    if (obj.kind == ObjectKind::ExpertVramSlab || obj.kind == ObjectKind::WeightVramSlab) {
        const double bw = obj.restore_bw_gbps > 0.0 ? obj.restore_bw_gbps : kDefaultPcieGbps;
        return std::max(1e-6, static_cast<double>(obj.bytes_used) / (bw * 1e9));
    }
    if (obj.kind == ObjectKind::WeightRamSlab) {
        const double bw = obj.restore_bw_gbps > 0.0 ? obj.restore_bw_gbps : kDefaultNvmeReadGbps;
        return std::max(1e-6, static_cast<double>(obj.bytes_used) / (bw * 1e9));
    }
    if (obj.measured_prompt_ms > 0.0) {
        return obj.measured_prompt_ms / 1000.0;
    }
    const ArbitratorModelSpec spec = spec_of(obj.model_id);
    const double tps = rates_.estimate_tps(obj.model_id, obj.tokens, spec.default_prefill_tps);
    return std::max(1e-6, static_cast<double>(obj.tokens) / std::max(1.0, tps));
}

double GlobalMemoryArbitrator::retention_value_density(const ResidentObject& obj, double now_s) const {
    if (obj.pinned) return std::numeric_limits<double>::infinity();
    const ArbitratorModelSpec spec = spec_of(obj.model_id);
    const double cost_s = recompute_cost_s(obj);
    const double age_s = std::max(0.0, now_s - obj.last_access_ts);
    const double tau = std::max(1.0, spec.decay_tau_s);
    const double recency = std::exp(-age_s / tau);
    const double size_gib = std::max(1e-6, static_cast<double>(obj.bytes_used) / kGiB);
    return (std::max(1e-3, spec.priority) * cost_s * recency) / size_gib;
}

std::vector<EvictionAction> GlobalMemoryArbitrator::plan_evictions(
    const std::vector<ResidentObject>& objects,
    int64_t target_free_bytes,
    double now_s,
    bool allow_cooldown_override,
    const std::map<std::string, std::pair<std::string, int64_t>>& peer_ram_targets) const {
    if (target_free_bytes <= 0) return {};

    struct Scored {
        double vd = 0.0;
        double cost_s = 0.0;
        const ResidentObject* obj = nullptr;
    };
    std::vector<Scored> scored;
    std::vector<Scored> cooling;
    for (const auto& obj : objects) {
        if (obj.pinned || obj.bytes_used <= 0) continue;
        const double vd = retention_value_density(obj, now_s);
        const double cost_s = recompute_cost_s(obj);
        if ((now_s - obj.last_access_ts) < cooldown_s_) {
            cooling.push_back(Scored{vd, cost_s, &obj});
        } else {
            scored.push_back(Scored{vd, cost_s, &obj});
        }
    }

    auto cmp = [](const Scored& a, const Scored& b) {
        if (a.vd != b.vd) return a.vd < b.vd;
        return a.obj->obj_id < b.obj->obj_id;
    };
    std::sort(scored.begin(), scored.end(), cmp);
    std::vector<Scored> candidates = std::move(scored);
    if (allow_cooldown_override) {
        std::sort(cooling.begin(), cooling.end(), cmp);
        candidates.insert(candidates.end(), cooling.begin(), cooling.end());
    }

    std::map<std::string, std::pair<std::string, int64_t>> peer_avail;
    for (const auto& [src, dst] : peer_ram_targets) {
        peer_avail[src] = {dst.first, std::max<int64_t>(0, dst.second)};
    }

    std::vector<EvictionAction> actions;
    int64_t freed = 0;
    for (const auto& cand : candidates) {
        if (freed >= target_free_bytes) break;
        const ResidentObject& obj = *cand.obj;
        EvictionAction act;
        act.obj = obj;
        act.value_density = cand.vd;
        act.recompute_cost_s = cand.cost_s;
        if (obj.kind == ObjectKind::ExpertVramSlab || obj.kind == ObjectKind::WeightVramSlab ||
            obj.kind == ObjectKind::WeightRamSlab) {
            act.op = EvictionOp::DropWeightSlab;
        } else if (obj.kind == ObjectKind::KvVram) {
            act.op = EvictionOp::ParkKvToRam;
        } else if (obj.kind == ObjectKind::KvRam) {
            auto pit = peer_avail.find(obj.node_id);
            if (pit != peer_avail.end() && pit->second.second >= obj.bytes_used) {
                act.op = EvictionOp::SpillKvToPeerRam;
                act.target_node_id = pit->second.first;
                pit->second.second -= obj.bytes_used;
            } else {
                act.op = EvictionOp::EvictKv;
            }
        } else {
            act.op = EvictionOp::EvictKv;
        }
        actions.push_back(std::move(act));
        freed += obj.bytes_used;
    }
    return actions;
}

}  // namespace moengine::program::serve_cpp
