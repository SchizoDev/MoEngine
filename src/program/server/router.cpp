// src/program/server/router.cpp - Multi-model router, SLEEP/WAKE RAM parking, and RAM guard.
#include "router.hpp"

#include "moengine/log.hpp"
#include "moengine/platform/memory.hpp"

#include <algorithm>
#include <chrono>
#include <climits>

namespace moengine::program::serve_cpp {

namespace {
double mono_now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}
}  // namespace

ModelRouter::ModelRouter(EngineClient& external_engine) : external_mode_(true) {
    Entry e;
    e.cfg.served_name = external_engine.model_name();
    e.cfg.model_path = external_engine.model_path();
    e.ptr = &external_engine;
    entries_.push_back(std::move(e));
    active_idx_ = 0;
}

ModelRouter::ModelRouter(ServeConfig cfg) : external_mode_(false), cfg_(std::move(cfg)) {
    for (const auto& m : cfg_.models) {
        Entry e;
        e.cfg = m;
        e.owned = std::make_unique<EngineClient>();
        e.ptr = e.owned.get();
        ArbitratorModelSpec spec;
        spec.model_id = m.served_name;
        spec.priority = m.priority;
        spec.decay_tau_s = m.decay_tau_s;
        arbitrator_.set_model_spec(spec);
        entries_.push_back(std::move(e));
    }
    active_idx_ = entries_.empty() ? -1 : 0;
}

ModelRouter::~ModelRouter() {
    stop_all();
}

void ModelRouter::set_avail_ram_fn(std::function<int64_t()> fn) {
    std::lock_guard<std::mutex> lk(mu_);
    avail_ram_fn_ = std::move(fn);
}

int64_t ModelRouter::query_avail_ram_mib() const {
    if (avail_ram_fn_) return avail_ram_fn_();
    return static_cast<int64_t>(moengine::platform::available_memory() >> 20);
}

EngineStartOptions ModelRouter::build_start_opts(const ModelEntryConfig& m) const {
    EngineStartOptions o;
    o.engine_bin = cfg_.engine_bin;
    o.model_path = m.model_path;
    o.served_model_name = m.served_name;
    o.stderr_log_path = cfg_.engine_log;
    o.max_queued = m.max_queued;
    o.fit_max_tokens = m.fit_max_tokens;
    o.extra_engine_args = m.engine_args;
    o.override_argv = m.override_argv;
    return o;
}

int ModelRouter::find_index_locked(const std::string& name, ResolvedModifier* out_modifier) const {
    if (out_modifier) *out_modifier = {};
    if (entries_.empty()) return -1;
    if (name.empty()) return active_idx_ >= 0 ? active_idx_ : 0;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        const std::string live_name = (e.ptr && !e.ptr->model_name().empty()) ? e.ptr->model_name() : e.cfg.served_name;
        if (name == live_name || name == e.cfg.served_name) return static_cast<int>(i);
        for (const auto& al : e.cfg.aliases) {
            if (name == al) return static_cast<int>(i);
        }
        for (const auto& sa : e.cfg.steering_aliases) {
            if (name == sa.alias) {
                if (out_modifier) {
                    out_modifier->steering_profile = sa.profile;
                    out_modifier->steering_alpha = sa.alpha;
                }
                return static_cast<int>(i);
            }
        }
        for (const auto& la : e.cfg.lora_aliases) {
            if (name == la.alias) {
                if (out_modifier) {
                    out_modifier->lora_adapter = la.adapter;
                    out_modifier->lora_scale = la.scale;
                }
                return static_cast<int>(i);
            }
        }
    }
    return -1;
}

bool ModelRouter::start_default(std::string& err) {
    if (external_mode_) return true;
    std::lock_guard<std::mutex> lk(mu_);
    if (entries_.empty()) {
        err = "no models configured";
        return false;
    }
    auto& e = entries_[0];
    if (!e.ptr->start(build_start_opts(e.cfg), err, cfg_.startup_timeout_ms)) return false;
    active_idx_ = 0;
    e.last_used_seq = ++use_seq_;
    e.last_used_ts = mono_now_s();
    e.parked = false;
    recompute_active_cache_budget_locked();
    return true;
}

void ModelRouter::recompute_active_cache_budget_locked() {
    if (external_mode_ || cfg_.ram_floor_mib <= 0) return;
    if (active_idx_ < 0 || static_cast<size_t>(active_idx_) >= entries_.size()) return;
    auto& act = entries_[static_cast<size_t>(active_idx_)];
    if (!act.ptr || !act.ptr->alive() || !act.ptr->ready() || act.ptr->asleep()) return;
    if (act.ptr->active_slots() > 0) return;
    const auto& raw = act.ptr->info().raw;
    if (raw.find("ram_ledger_usable_mib") == raw.end() && raw.find("host_kv_budget_mib") == raw.end()) return;
    const int64_t avail = query_avail_ram_mib();
    if (avail <= 0) return;
    const int64_t headroom = std::max<int64_t>(0, avail - cfg_.ram_floor_mib);
    const int64_t used_host = std::max<int64_t>(0, act.ptr->info().host_kv_used_mib + act.ptr->info().swap_preempt_mib);
    int64_t new_cap = used_host + headroom;
    if (cfg_.model_cache_mib > 0) new_cap = std::min<int64_t>(new_cap, cfg_.model_cache_mib);
    std::map<std::string, std::string> kv;
    std::string cerr;
    (void) act.ptr->run_control_command("CACHE BUDGET " + std::to_string(std::max<int64_t>(0, new_cap)),
                                        "CACHE ", kv, cerr, 5000);
}

void ModelRouter::stop_all() {
    stop_ram_guard();
    if (external_mode_) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& e : entries_) {
        if (e.owned) e.owned->stop();
        e.parked = false;
        e.parked_mib = 0;
    }
}

void ModelRouter::start_ram_guard() {
    if (external_mode_ || cfg_.ram_floor_mib <= 0) return;
    if (guard_running_.exchange(true)) return;
    guard_thread_ = std::thread([this] {
        while (guard_running_.load()) {
            for (int i = 0; i < 20 && guard_running_.load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (!guard_running_.load()) break;
            guard_once();
        }
    });
}

void ModelRouter::stop_ram_guard() {
    if (!guard_running_.exchange(false)) return;
    if (guard_thread_.joinable()) guard_thread_.join();
}

void ModelRouter::evict_lru_parked_locked(int64_t needed_free_mib, int64_t budget_cap_mib, int exclude_idx) {
    for (;;) {
        int64_t total_parked = 0;
        std::vector<ResidentObject> objs;
        std::map<std::string, int> obj_to_idx;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (static_cast<int>(i) == exclude_idx) continue;
            const auto& e = entries_[i];
            if (e.parked && e.ptr && e.ptr->alive()) {
                const int64_t pmib = std::max<int64_t>(1, e.parked_mib);
                total_parked += pmib;
                ResidentObject ro;
                ro.obj_id = "park:" + std::to_string(i);
                ro.model_id = e.cfg.served_name;
                ro.kind = ObjectKind::WeightRamSlab;
                ro.bytes_used = pmib << 20;
                ro.last_access_ts = e.last_used_ts;
                objs.push_back(ro);
                obj_to_idx[ro.obj_id] = static_cast<int>(i);
            }
        }
        if (objs.empty()) break;
        const int64_t avail = query_avail_ram_mib();
        const int64_t deficit_budget = (budget_cap_mib > 0 && total_parked > budget_cap_mib)
                                           ? (total_parked - budget_cap_mib)
                                           : 0;
        const int64_t deficit_floor = (needed_free_mib > 0 && avail < needed_free_mib)
                                          ? (needed_free_mib - avail)
                                          : 0;
        const int64_t need_mib = std::max(deficit_budget, deficit_floor);
        if (need_mib <= 0) break;

        const auto actions = arbitrator_.plan_evictions(objs, need_mib << 20, mono_now_s(), /*allow_cooldown_override=*/true);
        if (actions.empty()) break;
        const int victim = obj_to_idx[actions.front().obj.obj_id];
        auto& ve = entries_[static_cast<size_t>(victim)];
        moengine::log::info("moengine serve",
                            "arbitrator evicting parked model %s (vd=%.3f, prio=%.1f, avail=%lld MiB, floor=%lld MiB)",
                            ve.cfg.served_name.c_str(), actions.front().value_density, ve.cfg.priority,
                            static_cast<long long>(avail), static_cast<long long>(needed_free_mib));
        std::string uerr;
        (void) ve.ptr->unload(uerr);
        ve.parked = false;
        ve.parked_mib = 0;
        arbitrator_evictions_.fetch_add(1);
    }
}

void ModelRouter::guard_once() {
    std::lock_guard<std::mutex> lk(mu_);
    if (cfg_.ram_floor_mib <= 0) return;
    int64_t avail = query_avail_ram_mib();
    if (avail >= cfg_.ram_floor_mib) return;

    // 1. KV-last step: try batch-safe CACHE TRIM on active idle model first (zero disk writes).
    if (active_idx_ >= 0 && static_cast<size_t>(active_idx_) < entries_.size()) {
        auto& act = entries_[static_cast<size_t>(active_idx_)];
        if (act.ptr && act.ptr->alive() && act.ptr->ready() && !act.ptr->asleep()) {
            const int64_t trim_mib = std::max<int64_t>(1024, (cfg_.ram_floor_mib - avail) + 512);
            std::map<std::string, std::string> kv;
            std::string cerr;
            const auto rc = act.ptr->run_control_command(
                "CACHE TRIM " + std::to_string(trim_mib), "CACHE ", kv, cerr, 15000);
            if (rc == EngineClient::ControlResult::Ok) {
                avail = query_avail_ram_mib();
                if (avail >= cfg_.ram_floor_mib) return;
            }
        }
    }

    // 2. Final resort: evict LRU parked model only below evict_floor (2 GiB buffer when active model present).
    const bool has_active = (active_idx_ >= 0 && static_cast<size_t>(active_idx_) < entries_.size() &&
                             entries_[static_cast<size_t>(active_idx_)].ptr->alive());
    const int64_t evict_floor =
        (has_active && cfg_.ram_floor_mib > 3072) ? std::max<int64_t>(1024, cfg_.ram_floor_mib - 2048) : cfg_.ram_floor_mib;
    if (avail < evict_floor) {
        size_t before_parked = 0;
        for (const auto& e : entries_) if (e.parked && e.ptr && e.ptr->alive()) ++before_parked;
        evict_lru_parked_locked(evict_floor, cfg_.model_cache_mib, active_idx_);
        size_t after_parked = 0;
        for (const auto& e : entries_) if (e.parked && e.ptr && e.ptr->alive()) ++after_parked;
        if (after_parked < before_parked) {
            recompute_active_cache_budget_locked();
        }
    }
}

bool ModelRouter::park_or_unload_locked(Entry& e) {
    if (!e.ptr || !e.ptr->alive()) {
        e.parked = false;
        e.parked_mib = 0;
        return true;
    }
    if (!e.cfg.park || cfg_.model_cache_mib <= 0) {
        std::string uerr;
        (void) e.ptr->unload(uerr);
        e.parked = false;
        e.parked_mib = 0;
        return true;
    }

    // Pre-sleep KV-last trim if available RAM is already tight before SLEEP.
    const int64_t avail = query_avail_ram_mib();
    if (cfg_.ram_floor_mib > 0 && avail < cfg_.ram_floor_mib + 1024) {
        const int64_t trim_mib = std::max<int64_t>(1024, (cfg_.ram_floor_mib + 1024) - avail);
        std::map<std::string, std::string> tkv;
        std::string terr;
        (void) e.ptr->run_control_command("CACHE TRIM " + std::to_string(trim_mib), "CACHE ", tkv, terr, 15000);
    }

    std::map<std::string, std::string> kv;
    std::string serr;
    const auto rc = e.ptr->sleep_process(e.cfg.park_ram_mib, kv, serr);
    if (rc == EngineClient::ControlResult::Ok) {
        e.parked = true;
        e.parked_mib = 1024;
        if (auto it = kv.find("parked_mib"); it != kv.end()) {
            const long long v = std::strtoll(it->second.c_str(), nullptr, 10);
            if (v > 0) e.parked_mib = v;
        }
        moengine::log::info("moengine serve", "parked model %s in RAM via SLEEP + CUDA checkpoint",
                            e.cfg.served_name.c_str());
        return true;
    }
    moengine::log::warn("moengine serve", "SLEEP failed for %s (%s); unloading instead",
                        e.cfg.served_name.c_str(), serr.c_str());
    std::string uerr;
    (void) e.ptr->unload(uerr);
    e.parked = false;
    e.parked_mib = 0;
    return true;
}

bool ModelRouter::activate_model(const std::string& requested_model, EngineClient*& out_engine, std::string& out_err,
                                 ResolvedModifier* out_modifier) {
    out_engine = nullptr;
    if (out_modifier) *out_modifier = {};
    if (external_mode_) {
        out_engine = entries_[0].ptr;
        return true;
    }

    std::lock_guard<std::mutex> lk(mu_);
    const int idx = find_index_locked(requested_model, out_modifier);
    if (idx < 0) {
        out_err = "model '" + requested_model + "' not found";
        return false;
    }
    auto& target = entries_[static_cast<size_t>(idx)];
    if (idx == active_idx_ && target.ptr->alive() && target.ptr->ready() && !target.ptr->asleep()) {
        target.last_used_seq = ++use_seq_;
        target.last_used_ts = mono_now_s();
        out_engine = target.ptr;
        return true;
    }

    // Wait briefly if outgoing model has active slots (bounded drain), then park/unload outgoing.
    if (active_idx_ >= 0 && active_idx_ != idx) {
        auto& outgoing = entries_[static_cast<size_t>(active_idx_)];
        if (outgoing.ptr->active_slots() > 0) {
            out_err = "active model '" + outgoing.cfg.served_name + "' is busy; retry swap shortly";
            return false;
        }
        (void) park_or_unload_locked(outgoing);
    }

    // Enforce RAM floor and model-cache budget before waking/loading target, accounting for wake headroom (#296).
    const int64_t wake_headroom = (target.parked && target.parked_mib > 0) ? (target.parked_mib / 4) : 0;
    evict_lru_parked_locked(cfg_.ram_floor_mib + wake_headroom, cfg_.model_cache_mib, idx);

    // Wake parked model or cold-load it. On wake refusal, evict older parked models and retry before unloading (#296).
    if (target.parked && target.ptr->alive() && target.ptr->asleep()) {
        for (;;) {
            std::map<std::string, std::string> wkv;
            std::string werr;
            const auto rc = target.ptr->wake_process(wkv, werr);
            if (rc == EngineClient::ControlResult::Ok) {
                target.parked = false;
                target.parked_mib = 0;
                target.last_used_seq = ++use_seq_;
                target.last_used_ts = mono_now_s();
                active_idx_ = idx;
                out_engine = target.ptr;
                recompute_active_cache_budget_locked();
                moengine::log::info("moengine serve", "woke parked model %s via CUDA restore + WAKE",
                                    target.cfg.served_name.c_str());
                return true;
            }
            if (!target.ptr->alive()) {
                moengine::log::warn("moengine serve", "WAKE failed for %s (%s); child exited, cold-loading",
                                    target.cfg.served_name.c_str(), werr.c_str());
                break;
            }
            int victim = -1;
            uint64_t oldest = UINT64_MAX;
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (static_cast<int>(i) == idx) continue;
                const auto& pe = entries_[i];
                if (pe.parked && pe.ptr && pe.ptr->alive() && pe.last_used_seq < oldest) {
                    oldest = pe.last_used_seq;
                    victim = static_cast<int>(i);
                }
            }
            if (victim < 0) {
                moengine::log::warn("moengine serve", "WAKE failed for %s (%s) with no other parked models to evict; cold-loading",
                                    target.cfg.served_name.c_str(), werr.c_str());
                break;
            }
            auto& ve = entries_[static_cast<size_t>(victim)];
            moengine::log::warn("moengine serve",
                                "WAKE of %s failed (%s); evicting parked model %s and retrying wake",
                                target.cfg.served_name.c_str(), werr.c_str(), ve.cfg.served_name.c_str());
            std::string uerr;
            (void) ve.ptr->unload(uerr);
            ve.parked = false;
            ve.parked_mib = 0;
        }
        std::string uerr;
        (void) target.ptr->unload(uerr);
        target.parked = false;
        target.parked_mib = 0;
    }

    if (!target.ptr->alive() || !target.ptr->ready()) {
        for (;;) {
            if (target.ptr->start(build_start_opts(target.cfg), out_err, cfg_.startup_timeout_ms)) {
                break;
            }
            // If cold-load failed (e.g. tight RAM/VRAM) while another model is parked in RAM, evict oldest and retry.
            int victim = -1;
            uint64_t oldest = UINT64_MAX;
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (static_cast<int>(i) == idx) continue;
                const auto& pe = entries_[i];
                if (pe.parked && pe.ptr && pe.ptr->alive() && pe.last_used_seq < oldest) {
                    oldest = pe.last_used_seq;
                    victim = static_cast<int>(i);
                }
            }
            if (victim < 0) {
                moengine::log::error("moengine serve", "failed to load model %s: %s",
                                     target.cfg.served_name.c_str(), out_err.c_str());
                return false;
            }
            auto& ve = entries_[static_cast<size_t>(victim)];
            moengine::log::warn("moengine serve",
                                "load of %s failed (%s); evicting parked model %s and retrying",
                                target.cfg.served_name.c_str(), out_err.c_str(), ve.cfg.served_name.c_str());
            std::string uerr;
            (void) ve.ptr->unload(uerr);
            ve.parked = false;
            ve.parked_mib = 0;
        }
    }
    target.parked = false;
    target.parked_mib = 0;
    target.last_used_seq = ++use_seq_;
    target.last_used_ts = mono_now_s();
    active_idx_ = idx;
    out_engine = target.ptr;
    recompute_active_cache_budget_locked();
    return true;
}

EngineClient* ModelRouter::find_engine(const std::string& requested_model) const {
    std::lock_guard<std::mutex> lk(mu_);
    const int idx = find_index_locked(requested_model);
    return idx >= 0 ? entries_[static_cast<size_t>(idx)].ptr : nullptr;
}

EngineClient* ModelRouter::active_engine() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (entries_.empty()) return nullptr;
    const int idx = (active_idx_ >= 0 && static_cast<size_t>(active_idx_) < entries_.size()) ? active_idx_ : 0;
    return entries_[static_cast<size_t>(idx)].ptr;
}

bool ModelRouter::load_model(const std::string& name, std::string& out_err) {
    if (external_mode_) return entries_[0].ptr->reload(out_err);
    EngineClient* eng = nullptr;
    return activate_model(name, eng, out_err);
}

bool ModelRouter::unload_model(const std::string& name, std::string& out_err) {
    std::lock_guard<std::mutex> lk(mu_);
    const int idx = find_index_locked(name);
    if (idx < 0) {
        out_err = "model '" + name + "' not found";
        return false;
    }
    auto& e = entries_[static_cast<size_t>(idx)];
    if (!e.ptr->unload(out_err)) return false;
    e.parked = false;
    e.parked_mib = 0;
    return true;
}

bool ModelRouter::sleep_model(const std::string& name, int64_t ram_keep_mib,
                              std::map<std::string, std::string>& out_kv, std::string& out_err) {
    std::lock_guard<std::mutex> lk(mu_);
    const int idx = find_index_locked(name);
    if (idx < 0) {
        out_err = "model '" + name + "' not found";
        return false;
    }
    auto& e = entries_[static_cast<size_t>(idx)];
    const auto rc = e.ptr->sleep_process(ram_keep_mib, out_kv, out_err);
    if (rc != EngineClient::ControlResult::Ok) return false;
    e.parked = true;
    return true;
}

bool ModelRouter::wake_model(const std::string& name, std::map<std::string, std::string>& out_kv, std::string& out_err) {
    std::lock_guard<std::mutex> lk(mu_);
    const int idx = find_index_locked(name);
    if (idx < 0) {
        out_err = "model '" + name + "' not found";
        return false;
    }
    auto& e = entries_[static_cast<size_t>(idx)];
    const auto rc = e.ptr->wake_process(out_kv, out_err);
    if (rc != EngineClient::ControlResult::Ok) return false;
    e.parked = false;
    e.parked_mib = 0;
    active_idx_ = idx;
    return true;
}

std::vector<ModelStatusRow> ModelRouter::list_models() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<ModelStatusRow> rows;
    rows.reserve(entries_.size());
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        ModelStatusRow r;
        r.id = (e.ptr && !e.ptr->model_name().empty()) ? e.ptr->model_name() : e.cfg.served_name;
        r.model_path = e.cfg.model_path;
        r.aliases = e.cfg.aliases;
        for (const auto& sa : e.cfg.steering_aliases) r.aliases.push_back(sa.alias);
        for (const auto& la : e.cfg.lora_aliases) r.aliases.push_back(la.alias);
        r.active = (static_cast<int>(i) == active_idx_);
        r.loaded = e.ptr && e.ptr->alive() && e.ptr->ready();
        r.asleep = e.ptr && e.ptr->asleep();
        r.park_enabled = e.cfg.park;
        r.parked_mib = e.parked_mib;
        int64_t cfg_ctx = 0;
        for (size_t j = 0; j < e.cfg.engine_args.size(); ++j) {
            const std::string& a = e.cfg.engine_args[j];
            if ((a == "--max-model-len" || a == "--context" || a == "-c") && j + 1 < e.cfg.engine_args.size()) {
                cfg_ctx = std::strtoll(e.cfg.engine_args[j + 1].c_str(), nullptr, 10);
            } else if (a.rfind("--max-model-len=", 0) == 0) {
                cfg_ctx = std::strtoll(a.c_str() + 16, nullptr, 10);
            }
        }
        r.context = (r.loaded && e.ptr) ? e.ptr->info().context : (cfg_ctx > 0 ? cfg_ctx : (e.ptr ? e.ptr->info().context : 0));
        r.batch_slots = e.ptr ? e.ptr->batch_slots() : 1;
        r.active_slots = e.ptr ? e.ptr->active_slots() : 0;
        r.dialect = e.ptr ? dialect_name(e.ptr->dialect()) : "chatml";
        rows.push_back(std::move(r));
    }
    return rows;
}

size_t ModelRouter::model_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
}

size_t ModelRouter::parked_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = 0;
    for (const auto& e : entries_) {
        if (e.parked && e.ptr && e.ptr->alive()) ++n;
    }
    return n;
}

bool ModelRouter::any_alive_or_unloaded() const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_) {
        if (e.ptr && (e.ptr->alive() || e.ptr->unloaded_by_control())) return true;
    }
    return false;
}

}  // namespace moengine::program::serve_cpp
