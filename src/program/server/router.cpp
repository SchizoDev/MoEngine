// src/program/server/router.cpp - Multi-model router, bounded swap drain, SLEEP/WAKE RAM parking, and RAM guard.
#include "router.hpp"

#include "moengine/json.hpp"
#include "moengine/log.hpp"
#include "moengine/platform/memory.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <unordered_map>

namespace moengine::program::serve_cpp {

namespace {
double mono_now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct SwapBarrierGuard {
    std::mutex& mu;
    bool& swapping;
    std::condition_variable& cv;
    ~SwapBarrierGuard() {
        {
            std::lock_guard<std::mutex> lk(mu);
            swapping = false;
        }
        cv.notify_all();
    }
};
struct PartitionedArgs {
    std::string base_key;
    uint64_t transform_hash = 0;
    std::string switch_payload_json;
};

uint64_t fnv1a_64(const std::string& s) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ull;
    }
    return h;
}

/// Partitions `engine_args` into immutable `base_key` (all flags except `--plugin`, `--transform`,
/// `--transform-config`, and `--spec`) and runtime-switchable `SWITCH_TRANSFORM` payload JSON.
PartitionedArgs partition_engine_args(const std::string& model_path, const std::vector<std::string>& args) {
    std::vector<std::string> base_parts;
    std::vector<std::string> transforms;
    std::string transform_cfg;
    int spec_val = -1;

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto take_next = [&](std::string& dst) -> bool {
            if (i + 1 < args.size()) {
                dst = args[++i];
                return true;
            }
            return false;
        };
        if (a == "--plugin") {
            std::string dummy;
            (void) take_next(dummy);
        } else if (a.rfind("--plugin=", 0) == 0) {
            // runtime-switchable / ignored in base_key
        } else if (a == "--transform") {
            std::string v;
            if (take_next(v) && !v.empty()) transforms.push_back(v);
        } else if (a.rfind("--transform=", 0) == 0) {
            std::string v = a.substr(12);
            if (!v.empty()) transforms.push_back(v);
        } else if (a == "--transform-config") {
            (void) take_next(transform_cfg);
        } else if (a.rfind("--transform-config=", 0) == 0) {
            transform_cfg = a.substr(19);
        } else if (a == "--spec") {
            std::string v;
            if (take_next(v)) spec_val = static_cast<int>(std::strtol(v.c_str(), nullptr, 10));
        } else if (a.rfind("--spec=", 0) == 0) {
            spec_val = static_cast<int>(std::strtol(a.c_str() + 7, nullptr, 10));
        } else {
            base_parts.push_back(a);
        }
    }

    std::string base_key = model_path;
    for (const auto& p : base_parts) {
        base_key.push_back('\0');
        base_key += p;
    }

    std::sort(transforms.begin(), transforms.end());
    std::string hash_input;
    for (const auto& t : transforms) {
        hash_input += t;
        hash_input.push_back('=');
        hash_input += transform_cfg.empty() ? "{}" : transform_cfg;
        hash_input.push_back(';');
    }
    const uint64_t thash = transforms.empty() ? 0ull : fnv1a_64(hash_input);

    moengine::Json payload = moengine::Json::make_object();
    moengine::Json tarr = moengine::Json::make_array();
    for (const auto& t : transforms) {
        moengine::Json item = moengine::Json::make_object();
        item.set("name", moengine::Json::make_string(t));
        item.set("config", moengine::Json::make_string(transform_cfg.empty() ? "{}" : transform_cfg));
        tarr.push_back(std::move(item));
    }
    payload.set("transforms", std::move(tarr));
    payload.set("transform_hash", moengine::Json::make_string(std::to_string(thash)));
    if (spec_val >= 0) {
        payload.set("spec", moengine::Json::make_int(spec_val));
    }

    PartitionedArgs out;
    out.base_key = std::move(base_key);
    out.transform_hash = thash;
    out.switch_payload_json = payload.dump();
    return out;
}
}  // namespace

ModelLease::~ModelLease() {
    release();
}

ModelLease::ModelLease(ModelLease&& other) noexcept
    : router_(other.router_), idx_(other.idx_), engine_(other.engine_), modifier_(std::move(other.modifier_)) {
    other.router_ = nullptr;
    other.idx_ = -1;
    other.engine_ = nullptr;
    other.modifier_ = {};
}

ModelLease& ModelLease::operator=(ModelLease&& other) noexcept {
    if (this != &other) {
        release();
        router_ = other.router_;
        idx_ = other.idx_;
        engine_ = other.engine_;
        modifier_ = std::move(other.modifier_);
        other.router_ = nullptr;
        other.idx_ = -1;
        other.engine_ = nullptr;
        other.modifier_ = {};
    }
    return *this;
}

void ModelLease::release() {
    if (router_ && idx_ >= 0) {
        router_->release_lease(idx_);
    }
    router_ = nullptr;
    idx_ = -1;
    engine_ = nullptr;
    modifier_ = {};
}

ModelRouter::ModelRouter(EngineClient& external_engine) : external_mode_(true) {
    Entry e;
    e.cfg.served_name = external_engine.model_name();
    e.cfg.model_path = external_engine.model_path();
    e.ptr = &external_engine;
    entries_.push_back(std::move(e));
    active_idx_ = 0;
}

ModelRouter::ModelRouter(ServeConfig cfg) : external_mode_(false), cfg_(std::move(cfg)) {
    std::unordered_map<std::string, int> group_by_base_key;
    int next_group_id = 0;
    for (size_t i = 0; i < cfg_.models.size(); ++i) {
        const auto& m = cfg_.models[i];
        Entry e;
        e.cfg = m;
        const PartitionedArgs pa = partition_engine_args(m.model_path, m.engine_args);
        e.transform_hash = pa.transform_hash;
        e.switch_payload_json = pa.switch_payload_json;

        const bool can_share = m.override_argv.empty() && !m.model_path.empty();
        int shared_owner = -1;
        if (can_share) {
            auto it = group_by_base_key.find(pa.base_key);
            if (it != group_by_base_key.end()) {
                shared_owner = it->second;
            } else {
                group_by_base_key.emplace(pa.base_key, static_cast<int>(i));
            }
        }

        if (shared_owner >= 0) {
            e.group_id = entries_[static_cast<size_t>(shared_owner)].group_id;
            e.group_owner_idx = shared_owner;
            e.ptr = entries_[static_cast<size_t>(shared_owner)].ptr;
        } else {
            e.group_id = next_group_id++;
            e.group_owner_idx = static_cast<int>(i);
            e.owned = std::make_unique<EngineClient>();
            e.ptr = e.owned.get();
        }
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

void ModelRouter::release_lease(int idx) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (idx >= 0 && static_cast<size_t>(idx) < entries_.size()) {
            if (entries_[static_cast<size_t>(idx)].in_flight_leases > 0) {
                --entries_[static_cast<size_t>(idx)].in_flight_leases;
            }
        }
    }
    lease_cv_.notify_all();
}

void ModelRouter::set_avail_ram_fn(std::function<int64_t()> fn) {
    std::lock_guard<std::mutex> lk(mu_);
    avail_ram_fn_ = std::move(fn);
}

int64_t ModelRouter::query_avail_ram_mib() const {
    std::function<int64_t()> fn;
    {
        std::lock_guard<std::mutex> lk(mu_);
        fn = avail_ram_fn_;
    }
    if (fn) return fn();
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
    // Cache defense-in-depth (strictly opt-in per no-default-disk-kv): only when disk KV is explicitly
    // enabled, isolate per-served_name subdir if multiple entries share model_path with differing engine_args.
    bool shared_path_diff_args = false;
    for (const auto& e : entries_) {
        if (&e.cfg != &m && e.cfg.model_path == m.model_path && e.cfg.engine_args != m.engine_args) {
            shared_path_diff_args = true;
            break;
        }
    }
    if (shared_path_diff_args && !m.served_name.empty()) {
        bool disk_kv_on = false;
        size_t dir_val_idx = o.extra_engine_args.size();
        for (size_t i = 0; i < o.extra_engine_args.size(); ++i) {
            const std::string& a = o.extra_engine_args[i];
            if (a == "--conversation-cache-disk-mib" && i + 1 < o.extra_engine_args.size()) {
                disk_kv_on = std::strtoll(o.extra_engine_args[i + 1].c_str(), nullptr, 10) > 0;
            } else if (a == "--conversation-cache-dir" && i + 1 < o.extra_engine_args.size()) {
                dir_val_idx = i + 1;
            }
        }
        if (disk_kv_on && dir_val_idx < o.extra_engine_args.size()) {
            std::string safe = m.served_name;
            for (char& ch : safe) {
                if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '-' || ch == '_' || ch == '.')) ch = '_';
            }
            o.extra_engine_args[dir_val_idx] += "/" + safe;
        }
    }
    return o;
}

int ModelRouter::find_index_locked(const std::string& name, ResolvedModifier* out_modifier,
                                   std::string* out_tag_err) const {
    if (out_modifier) *out_modifier = {};
    if (out_tag_err) out_tag_err->clear();
    if (entries_.empty()) return -1;
    if (name.empty()) return active_idx_ >= 0 ? active_idx_ : 0;
    // 1. Exact match first (100% backward-compatible with existing moengine_config.json).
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
    // 2. Composable tag resolution: longest-prefix match on tag_separator boundary.
    int best_idx = -1;
    size_t best_prefix_len = 0;
    std::string best_sep;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        if (!e.cfg.composable_tags || e.cfg.tag_separator.empty()) continue;
        const std::string& sep = e.cfg.tag_separator;
        auto try_prefix = [&](const std::string& base) {
            if (base.empty() || name.size() <= base.size() + sep.size()) return;
            if (name.compare(0, base.size(), base) == 0 &&
                name.compare(base.size(), sep.size(), sep) == 0) {
                if (base.size() > best_prefix_len) {
                    best_prefix_len = base.size();
                    best_idx = static_cast<int>(i);
                    best_sep = sep;
                }
            }
        };
        try_prefix(e.cfg.served_name);
        if (e.ptr && !e.ptr->model_name().empty()) try_prefix(e.ptr->model_name());
        for (const auto& al : e.cfg.aliases) try_prefix(al);
    }
    if (best_idx < 0) return -1;

    const auto& e = entries_[static_cast<size_t>(best_idx)];
    const std::string suffix = name.substr(best_prefix_len + best_sep.size());
    std::vector<std::string> tags;
    for (size_t pos = 0; pos <= suffix.size();) {
        const size_t next = suffix.find(best_sep, pos);
        const std::string tok = (next == std::string::npos) ? suffix.substr(pos) : suffix.substr(pos, next - pos);
        if (tok.empty()) {
            if (out_tag_err) *out_tag_err = "invalid empty tag in model '" + name + "'";
            return -2;
        }
        tags.push_back(tok);
        if (next == std::string::npos) break;
        pos = next + best_sep.size();
    }
    ResolvedModifier composed{};
    bool has_steer = false;
    bool has_lora = false;
    for (const std::string& tag : tags) {
        bool matched = false;
        const std::string full_tag = e.cfg.served_name + best_sep + tag;
        const std::string sep_tag = best_sep + tag;
        for (const auto& sa : e.cfg.steering_aliases) {
            if (sa.alias == full_tag || sa.alias == sep_tag || sa.alias == tag) {
                if (has_steer) {
                    if (out_tag_err) *out_tag_err = "conflicting/duplicate steering tag ':" + tag + "' in '" + name + "'";
                    return -2;
                }
                composed.steering_profile = sa.profile;
                composed.steering_alpha = sa.alpha;
                has_steer = true;
                matched = true;
                break;
            }
        }
        if (matched) continue;
        for (const auto& la : e.cfg.lora_aliases) {
            if (la.alias == full_tag || la.alias == sep_tag || la.alias == tag) {
                if (has_lora) {
                    if (out_tag_err) *out_tag_err = "conflicting/duplicate lora tag ':" + tag + "' in '" + name + "'";
                    return -2;
                }
                composed.lora_adapter = la.adapter;
                composed.lora_scale = la.scale;
                has_lora = true;
                matched = true;
                break;
            }
        }
        if (!matched) {
            if (out_tag_err) *out_tag_err = "unknown variant tag '" + tag + "' for model '" + e.cfg.served_name + "'";
            return -2;
        }
    }
    if (out_modifier) *out_modifier = composed;
    return best_idx;
}

size_t ModelRouter::reap_dead_parked_locked() {
    size_t reaped = 0;
    for (auto& e : entries_) {
        if (e.parked && (!e.ptr || !e.ptr->alive())) {
            e.parked = false;
            e.parked_mib = 0;
            ++reaped;
        }
    }
    if (reaped > 0) budget_recompute_pending_.store(true);
    return reaped;
}

bool ModelRouter::start_default(std::string& err) {
    if (external_mode_) return true;
    std::lock_guard<std::mutex> swap_lk(swap_mu_);
    if (entries_.empty()) {
        err = "no models configured";
        return false;
    }
    auto& e = entries_[0];
    if (!e.ptr->start(build_start_opts(e.cfg), err, cfg_.startup_timeout_ms)) return false;
    const int64_t est_ram = e.ptr->estimated_ram_mib();
    {
        std::lock_guard<std::mutex> lk(mu_);
        active_idx_ = 0;
        e.last_used_seq = ++use_seq_;
        e.last_used_ts = mono_now_s();
        e.parked = false;
        e.parked_mib = 0;
        if (est_ram > e.last_known_ram_mib) e.last_known_ram_mib = est_ram;
    }
    recompute_active_cache_budget_swap_locked();
    return true;
}

bool ModelRouter::recompute_active_cache_budget_swap_locked() {
    if (external_mode_ || cfg_.ram_floor_mib <= 0) {
        budget_recompute_pending_.store(false);
        return true;
    }
    EngineClient* act_ptr = nullptr;
    bool act_has_leases = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (active_idx_ < 0 || static_cast<size_t>(active_idx_) >= entries_.size()) {
            budget_recompute_pending_.store(false);
            return true;
        }
        const auto& act = entries_[static_cast<size_t>(active_idx_)];
        act_ptr = act.ptr;
        act_has_leases = act.in_flight_leases > 0;
    }
    if (!act_ptr || !act_ptr->alive() || act_ptr->asleep()) {
        budget_recompute_pending_.store(false);
        return true;
    }
    if (!act_ptr->ready() || act_has_leases || act_ptr->is_busy()) {
        budget_recompute_pending_.store(true);
        return false;
    }
    const EngineInfo snap = act_ptr->info_snapshot();
    if (snap.raw.find("ram_ledger_usable_mib") == snap.raw.end() &&
        snap.raw.find("host_kv_budget_mib") == snap.raw.end()) {
        budget_recompute_pending_.store(false);
        return true;
    }
    const int64_t avail = query_avail_ram_mib();
    if (avail <= 0) return false;
    const int64_t headroom = std::max<int64_t>(0, avail - cfg_.ram_floor_mib);
    const int64_t used_host = std::max<int64_t>(0, snap.host_kv_used_mib + snap.swap_preempt_mib);
    int64_t new_cap = used_host + headroom;
    if (cfg_.model_cache_mib > 0) new_cap = std::min<int64_t>(new_cap, cfg_.model_cache_mib);
    std::map<std::string, std::string> kv;
    std::string cerr;
    const auto rc = act_ptr->run_control_command("CACHE BUDGET " + std::to_string(std::max<int64_t>(0, new_cap)),
                                                 "CACHE ", kv, cerr, 5000);
    if (rc == EngineClient::ControlResult::Busy) {
        budget_recompute_pending_.store(true);
        return false;
    }
    budget_recompute_pending_.store(false);
    return rc == EngineClient::ControlResult::Ok;
}

void ModelRouter::stop_all() {
    stop_ram_guard();
    if (external_mode_) return;
    std::lock_guard<std::mutex> swap_lk(swap_mu_);
    for (auto& e : entries_) {
        if (e.owned) e.owned->stop();
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& e : entries_) {
            e.parked = false;
            e.parked_mib = 0;
        }
    }
}

void ModelRouter::start_ram_guard() {
    if (external_mode_ || cfg_.ram_floor_mib <= 0) return;
    if (guard_running_.exchange(true)) return;
    guard_thread_ = std::thread([this] {
        while (guard_running_.load()) {
            for (int i = 0; i < 5 && guard_running_.load(); ++i) {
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

void ModelRouter::evict_lru_parked_swap_locked(int64_t needed_free_mib, int64_t budget_cap_mib, int exclude_idx) {
    for (;;) {
        int64_t total_parked = 0;
        std::vector<ResidentObject> objs;
        std::map<std::string, int> obj_to_idx;
        {
            std::lock_guard<std::mutex> lk(mu_);
            reap_dead_parked_locked();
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
        ve.ptr->force_unload();
        {
            std::lock_guard<std::mutex> lk(mu_);
            ve.parked = false;
            ve.parked_mib = 0;
        }
        arbitrator_evictions_.fetch_add(1);
    }
}

void ModelRouter::guard_once() {
    std::unique_lock<std::mutex> swap_lk(swap_mu_, std::try_to_lock);
    if (!swap_lk.owns_lock()) return;  // swap in progress; skip this tick
    if (cfg_.ram_floor_mib <= 0) return;

    int act_idx = -1;
    EngineClient* act_ptr = nullptr;
    bool act_has_leases = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        reap_dead_parked_locked();
        act_idx = active_idx_;
        if (act_idx >= 0 && static_cast<size_t>(act_idx) < entries_.size()) {
            act_ptr = entries_[static_cast<size_t>(act_idx)].ptr;
            act_has_leases = entries_[static_cast<size_t>(act_idx)].in_flight_leases > 0;
        }
    }

    const bool has_active = act_ptr && act_ptr->alive();
    const bool act_busy = has_active && (act_has_leases || act_ptr->is_busy());

    // Flush any deferred CACHE BUDGET recompute (e.g. after evicting or reaping a parked model while active was busy)
    // as soon as the active model is idle, even when available RAM is now comfortably above `ram_floor_mib`.
    if (budget_recompute_pending_.load() && has_active && !act_busy && act_ptr->ready() && !act_ptr->asleep()) {
        (void) recompute_active_cache_budget_swap_locked();
    }

    int64_t avail = query_avail_ram_mib();
    if (avail >= cfg_.ram_floor_mib) return;

    // 1. KV-last step: try batch-safe CACHE TRIM on active idle model first (zero disk writes).
    if (has_active && !act_busy && act_ptr->ready() && !act_ptr->asleep()) {
        const int64_t trim_mib = std::max<int64_t>(1024, (cfg_.ram_floor_mib - avail) + 512);
        std::map<std::string, std::string> kv;
        std::string cerr;
        const auto rc = act_ptr->run_control_command(
            "CACHE TRIM " + std::to_string(trim_mib), "CACHE ", kv, cerr, 5000);
        if (rc == EngineClient::ControlResult::Ok) {
            avail = query_avail_ram_mib();
            if (avail >= cfg_.ram_floor_mib) return;
        }
    }

    // 2. Evict LRU parked models: immediately at `ram_floor_mib` when active model is busy (e.g. long prefill
    // growing host KV faster than the 2 GiB buffer), or below `evict_floor` when active model is idle.
    const int64_t evict_floor =
        (has_active && !act_busy && cfg_.ram_floor_mib > 3072)
            ? std::max<int64_t>(1024, cfg_.ram_floor_mib - 2048)
            : cfg_.ram_floor_mib;
    if (avail < evict_floor) {
        size_t before_parked = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& e : entries_) if (e.parked && e.ptr && e.ptr->alive()) ++before_parked;
        }
        evict_lru_parked_swap_locked(evict_floor, cfg_.model_cache_mib, act_idx);
        size_t after_parked = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& e : entries_) if (e.parked && e.ptr && e.ptr->alive()) ++after_parked;
        }
        if (after_parked < before_parked) {
            budget_recompute_pending_.store(true);
            (void) recompute_active_cache_budget_swap_locked();
        }
    }
}

bool ModelRouter::park_or_unload_swap_locked(int idx, std::string& out_err) {
    auto& e = entries_[static_cast<size_t>(idx)];
    if (!e.ptr || !e.ptr->alive()) {
        std::lock_guard<std::mutex> lk(mu_);
        e.parked = false;
        e.parked_mib = 0;
        return true;
    }

    const int64_t est_ram = e.ptr->estimated_ram_mib();
    if (est_ram > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        e.last_known_ram_mib = std::max(e.last_known_ram_mib, est_ram);
    }

    if (!e.cfg.park || cfg_.model_cache_mib <= 0) {
        std::string uerr;
        if (!e.ptr->unload(uerr)) {
            out_err = "failed to unload active model '" + e.cfg.served_name + "': " + uerr;
            moengine::log::error("moengine serve", "%s", out_err.c_str());
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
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
        int64_t pmib = std::max<int64_t>(1024, est_ram);
        if (auto it = kv.find("parked_mib"); it != kv.end()) {
            const long long v = std::strtoll(it->second.c_str(), nullptr, 10);
            if (v > 0) pmib = v;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            e.parked = true;
            e.parked_mib = pmib;
            e.last_known_ram_mib = std::max(e.last_known_ram_mib, pmib);
        }
        moengine::log::info("moengine serve", "parked model %s in RAM via SLEEP + CUDA checkpoint",
                            e.cfg.served_name.c_str());
        return true;
    }

    if (rc == EngineClient::ControlResult::Busy) {
        out_err = "active model '" + e.cfg.served_name + "' is busy; retry swap shortly";
        return false;
    }

    moengine::log::warn("moengine serve", "SLEEP failed for %s (%s); unloading instead",
                        e.cfg.served_name.c_str(), serr.c_str());
    std::string uerr;
    if (!e.ptr->unload(uerr)) {
        out_err = "failed to unload active model '" + e.cfg.served_name + "' after SLEEP failed: " + uerr;
        moengine::log::error("moengine serve", "%s", out_err.c_str());
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        e.parked = false;
        e.parked_mib = 0;
    }
    return true;
}

bool ModelRouter::activate_or_acquire(const std::string& requested_model, bool take_lease, ModelLease* out_lease,
                                      EngineClient*& out_engine, std::string& out_err,
                                      ResolvedModifier* out_modifier, AcquireStatus* out_status) {
    out_engine = nullptr;
    if (out_modifier) *out_modifier = {};
    if (out_lease) out_lease->release();
    if (out_status) *out_status = AcquireStatus::Unavailable;

    if (external_mode_) {
        if (take_lease && out_lease) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++entries_[0].in_flight_leases;
            }
            *out_lease = ModelLease(this, 0, entries_[0].ptr, {});
        }
        out_engine = entries_[0].ptr;
        if (out_status) *out_status = AcquireStatus::Ok;
        return true;
    }

    // Fast path: target is already active, ready, awake, and no swap is in flight.
    {
        std::unique_lock<std::mutex> lk(mu_);
        lease_cv_.wait(lk, [&] { return !swapping_; });
        ResolvedModifier mod;
        std::string tag_err;
        const int idx = find_index_locked(requested_model, &mod, &tag_err);
        if (idx == -2) {
            out_err = tag_err;
            if (out_status) *out_status = AcquireStatus::InvalidTag;
            return false;
        }
        if (idx < 0) {
            out_err = "model '" + requested_model + "' not found";
            if (out_status) *out_status = AcquireStatus::NotFound;
            return false;
        }
        auto& target = entries_[static_cast<size_t>(idx)];
        if (idx == active_idx_ && target.ptr->alive() && target.ptr->ready() && !target.ptr->asleep()) {
            target.last_used_seq = ++use_seq_;
            target.last_used_ts = mono_now_s();
            if (take_lease && out_lease) {
                ++target.in_flight_leases;
                *out_lease = ModelLease(this, idx, target.ptr, mod);
            }
            if (out_modifier) *out_modifier = mod;
            out_engine = target.ptr;
            if (out_status) *out_status = AcquireStatus::Ok;
            return true;
        }
    }

    // Slow path: serialize swap/wake/cold-load under `swap_mu_` while keeping `mu_` free during blocking IPC.
    std::lock_guard<std::mutex> swap_lk(swap_mu_);

    ResolvedModifier mod;
    int idx = -1;
    int outgoing_idx = -1;
    bool target_parked = false;
    int64_t target_parked_mib = 0;
    int64_t target_known_ram_mib = 0;
    {
        std::unique_lock<std::mutex> lk(mu_);
        reap_dead_parked_locked();
        std::string tag_err;
        idx = find_index_locked(requested_model, &mod, &tag_err);
        if (idx == -2) {
            out_err = tag_err;
            if (out_status) *out_status = AcquireStatus::InvalidTag;
            return false;
        }
        if (idx < 0) {
            out_err = "model '" + requested_model + "' not found";
            if (out_status) *out_status = AcquireStatus::NotFound;
            return false;
        }
        auto& target = entries_[static_cast<size_t>(idx)];
        if (idx == active_idx_ && target.ptr->alive() && target.ptr->ready() && !target.ptr->asleep()) {
            target.last_used_seq = ++use_seq_;
            target.last_used_ts = mono_now_s();
            if (take_lease && out_lease) {
                ++target.in_flight_leases;
                *out_lease = ModelLease(this, idx, target.ptr, mod);
            }
            if (out_modifier) *out_modifier = mod;
            out_engine = target.ptr;
            if (out_status) *out_status = AcquireStatus::Ok;
            return true;
        }
        // Enter swap barrier: new fast-path requests wait until swap finishes or aborts.
        swapping_ = true;
        outgoing_idx = active_idx_;
        target_parked = target.parked;
        target_parked_mib = target.parked_mib;
        target_known_ram_mib = target.last_known_ram_mib;
    }

    struct SwapGuard {
        ModelRouter* self;
        ~SwapGuard() {
            {
                std::lock_guard<std::mutex> lk(self->mu_);
                self->swapping_ = false;
            }
            self->lease_cv_.notify_all();
        }
    } swap_guard{this};

    // 1. Bounded drain of the outgoing model before parking/unloading it (Issue #16).
    if (outgoing_idx >= 0 && outgoing_idx != idx) {
        auto& outgoing = entries_[static_cast<size_t>(outgoing_idx)];
        const int drain_ms = std::max(0, cfg_.swap_drain_timeout_ms);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(drain_ms);
        bool drained = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            for (;;) {
                const bool busy = (outgoing.in_flight_leases > 0) ||
                                  (outgoing.ptr && outgoing.ptr->alive() && outgoing.ptr->is_busy());
                if (!busy) {
                    drained = true;
                    break;
                }
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) break;
                const auto step = std::min(deadline - now,
                                           std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                               std::chrono::milliseconds(25)));
                lease_cv_.wait_for(lk, step, [&] {
                    return outgoing.in_flight_leases == 0 &&
                           (!outgoing.ptr || !outgoing.ptr->alive() || !outgoing.ptr->is_busy());
                });
            }
        }
        if (!drained) {
            out_err = "active model '" + outgoing.cfg.served_name + "' is busy; retry swap shortly";
            if (out_status) *out_status = AcquireStatus::Busy;
            return false;
        }

        // In-place base <-> :fast switch within the same SharedEngineGroup (zero process unload / host-arena re-pin).
        auto& target_in_group = entries_[static_cast<size_t>(idx)];
        if (outgoing.group_id >= 0 && outgoing.group_id == target_in_group.group_id &&
            target_in_group.ptr && target_in_group.ptr->alive() && target_in_group.ptr->ready() &&
            !target_in_group.ptr->asleep()) {
            std::map<std::string, std::string> skv;
            std::string serr;
            const auto src = target_in_group.ptr->switch_transform(target_in_group.switch_payload_json, skv, serr);
            if (src == EngineClient::ControlResult::Ok) {
                std::lock_guard<std::mutex> lk(mu_);
                active_idx_ = idx;
                target_in_group.parked = false;
                target_in_group.last_used_seq = ++use_seq_;
                target_in_group.last_used_ts = mono_now_s();
                const auto info = target_in_group.ptr->info();
                target_in_group.cached_lossy = info.lossy;
                target_in_group.cached_effect_summary = info.effect_summary;
                if (take_lease && out_lease) {
                    ++target_in_group.in_flight_leases;
                    *out_lease = ModelLease(this, idx, target_in_group.ptr, mod);
                }
                if (out_modifier) *out_modifier = mod;
                out_engine = target_in_group.ptr;
                if (out_status) *out_status = AcquireStatus::Ok;
                moengine::log::info("moengine serve", "in-place SWITCH_TRANSFORM %s -> %s (lossy=%d)",
                                    outgoing.cfg.served_name.c_str(), target_in_group.cfg.served_name.c_str(),
                                    info.lossy ? 1 : 0);
                return true;
            }
            if (src == EngineClient::ControlResult::Busy) {
                out_err = serr.empty() ? "engine busy during SWITCH_TRANSFORM" : serr;
                if (out_status) *out_status = AcquireStatus::Busy;
                return false;
            }
            if (src != EngineClient::ControlResult::EngineDown) {
                out_err = serr.empty() ? "SWITCH_TRANSFORM failed" : serr;
                if (out_status) *out_status = AcquireStatus::Unavailable;
                return false;
            }
            moengine::log::warn("moengine serve",
                                "SWITCH_TRANSFORM failed with EngineDown (%s); falling back to cold-load",
                                serr.c_str());
        } else {
            if (!park_or_unload_swap_locked(outgoing_idx, out_err)) {
                return false;
            }
        }
    }

    auto& target = entries_[static_cast<size_t>(idx)];
    const bool target_alive_asleep = target_parked && target.ptr->alive() && target.ptr->asleep();

    // 2. Enforce RAM floor and model-cache budget before waking or cold-loading target.
    // For cold loads, reserve the target's known RAM footprint (when previously observed) so a large MoE
    // model does not cold-load on top of a parked model and trigger the Linux OOM killer.
    const int64_t pre_headroom = target_alive_asleep
                                     ? (target_parked_mib > 0 ? (target_parked_mib / 4) : 0)
                                     : (target_known_ram_mib > 0 ? target_known_ram_mib : 1024);
    evict_lru_parked_swap_locked(cfg_.ram_floor_mib + pre_headroom, cfg_.model_cache_mib, idx);

    // 3. Wake parked model or cold-load it. On wake refusal, evict older parked models and retry before cold-loading.
    if (target_alive_asleep) {
        for (;;) {
            if (!target.ptr->alive()) {
                moengine::log::warn("moengine serve", "parked model %s exited before WAKE; cold-loading",
                                    target.cfg.served_name.c_str());
                break;
            }
            std::map<std::string, std::string> wkv;
            std::string werr;
            const auto rc = target.ptr->wake_process(wkv, werr);
            if (rc == EngineClient::ControlResult::Ok) {
                const int64_t est_ram = target.ptr->estimated_ram_mib();
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    target.parked = false;
                    target.parked_mib = 0;
                    if (est_ram > target.last_known_ram_mib) target.last_known_ram_mib = est_ram;
                    target.last_used_seq = ++use_seq_;
                    target.last_used_ts = mono_now_s();
                    active_idx_ = idx;
                }
                if (cfg_.ram_floor_mib > 0 && query_avail_ram_mib() < cfg_.ram_floor_mib) {
                    evict_lru_parked_swap_locked(cfg_.ram_floor_mib, cfg_.model_cache_mib, idx);
                }
                recompute_active_cache_budget_swap_locked();
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (take_lease && out_lease) {
                        ++target.in_flight_leases;
                        *out_lease = ModelLease(this, idx, target.ptr, mod);
                    }
                }
                if (out_modifier) *out_modifier = mod;
                out_engine = target.ptr;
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
            {
                std::lock_guard<std::mutex> lk(mu_);
                reap_dead_parked_locked();
                for (size_t i = 0; i < entries_.size(); ++i) {
                    if (static_cast<int>(i) == idx) continue;
                    const auto& pe = entries_[i];
                    if (pe.parked && pe.ptr && pe.ptr->alive() && pe.last_used_seq < oldest) {
                        oldest = pe.last_used_seq;
                        victim = static_cast<int>(i);
                    }
                }
            }
            if (victim < 0) {
                moengine::log::warn("moengine serve",
                                    "WAKE failed for %s (%s) with no other parked models to evict; cold-loading",
                                    target.cfg.served_name.c_str(), werr.c_str());
                break;
            }
            auto& ve = entries_[static_cast<size_t>(victim)];
            moengine::log::warn("moengine serve",
                                "WAKE of %s failed (%s); evicting parked model %s and retrying wake",
                                target.cfg.served_name.c_str(), werr.c_str(), ve.cfg.served_name.c_str());
            ve.ptr->force_unload();
            {
                std::lock_guard<std::mutex> lk(mu_);
                ve.parked = false;
                ve.parked_mib = 0;
            }
        }
        target.ptr->force_unload();
        {
            std::lock_guard<std::mutex> lk(mu_);
            target.parked = false;
            target.parked_mib = 0;
        }
    }

    // 4. Cold-load target if not running/ready.
    if (!target.ptr->alive() || !target.ptr->ready()) {
        for (;;) {
            if (target.ptr->start(build_start_opts(target.cfg), out_err, cfg_.startup_timeout_ms)) {
                break;
            }
            int victim = -1;
            uint64_t oldest = UINT64_MAX;
            {
                std::lock_guard<std::mutex> lk(mu_);
                reap_dead_parked_locked();
                for (size_t i = 0; i < entries_.size(); ++i) {
                    if (static_cast<int>(i) == idx) continue;
                    const auto& pe = entries_[i];
                    if (pe.parked && pe.ptr && pe.ptr->alive() && pe.last_used_seq < oldest) {
                        oldest = pe.last_used_seq;
                        victim = static_cast<int>(i);
                    }
                }
            }
            if (victim < 0) {
                moengine::log::error("moengine serve", "failed to load model %s: %s",
                                     target.cfg.served_name.c_str(), out_err.c_str());
                // R1-03: rollback wake of the previous parked active model if target cold-load failed.
                if (outgoing_idx >= 0 && outgoing_idx != idx &&
                    static_cast<size_t>(outgoing_idx) < entries_.size()) {
                    auto& prev = entries_[static_cast<size_t>(outgoing_idx)];
                    bool can_rollback = false;
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        can_rollback = prev.parked && prev.ptr && prev.ptr->alive() && prev.ptr->asleep();
                    }
                    if (can_rollback) {
                        std::map<std::string, std::string> rkv;
                        std::string rerr;
                        const auto rrc = prev.ptr->wake_process(rkv, rerr);
                        if (rrc == EngineClient::ControlResult::Ok) {
                            std::lock_guard<std::mutex> lk(mu_);
                            prev.parked = false;
                            prev.parked_mib = 0;
                            active_idx_ = outgoing_idx;
                            moengine::log::info("moengine serve", "rolled back to previous model %s after load failure",
                                                prev.cfg.served_name.c_str());
                        }
                    }
                }
                return false;
            }
            auto& ve = entries_[static_cast<size_t>(victim)];
            moengine::log::warn("moengine serve",
                                "load of %s failed (%s); evicting parked model %s and retrying",
                                target.cfg.served_name.c_str(), out_err.c_str(), ve.cfg.served_name.c_str());
            ve.ptr->force_unload();
            {
                std::lock_guard<std::mutex> lk(mu_);
                ve.parked = false;
                ve.parked_mib = 0;
            }
        }
    }

    const int64_t est_ram = target.ptr->estimated_ram_mib();
    {
        std::lock_guard<std::mutex> lk(mu_);
        target.parked = false;
        target.parked_mib = 0;
        if (est_ram > target.last_known_ram_mib) target.last_known_ram_mib = est_ram;
        target.last_used_seq = ++use_seq_;
        target.last_used_ts = mono_now_s();
        active_idx_ = idx;
    }

    // 5. Post-load RAM floor check: if cold-loading pushed available RAM below floor while another model
    // sits parked in RAM, evict parked models immediately before budgeting host KV.
    if (cfg_.ram_floor_mib > 0 && query_avail_ram_mib() < cfg_.ram_floor_mib) {
        evict_lru_parked_swap_locked(cfg_.ram_floor_mib, cfg_.model_cache_mib, idx);
    }
    recompute_active_cache_budget_swap_locked();

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (take_lease && out_lease) {
            ++target.in_flight_leases;
            *out_lease = ModelLease(this, idx, target.ptr, mod);
        }
    }
    if (out_modifier) *out_modifier = mod;
    out_engine = target.ptr;
    if (out_status) *out_status = AcquireStatus::Ok;
    return true;
}

bool ModelRouter::acquire_model(const std::string& requested_model, ModelLease& out_lease, std::string& out_err,
                                AcquireStatus* out_status) {
    EngineClient* eng = nullptr;
    const bool ok = activate_or_acquire(requested_model, /*take_lease=*/true, &out_lease, eng, out_err, nullptr, out_status);
    if (!ok && out_status && *out_status == AcquireStatus::Unavailable && out_err.find("is busy") != std::string::npos) {
        *out_status = AcquireStatus::Busy;
    }
    return ok;
}

bool ModelRouter::activate_model(const std::string& requested_model, EngineClient*& out_engine, std::string& out_err,
                                 ResolvedModifier* out_modifier) {
    return activate_or_acquire(requested_model, /*take_lease=*/false, nullptr, out_engine, out_err, out_modifier, nullptr);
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
    std::lock_guard<std::mutex> swap_lk(swap_mu_);
    int idx = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        idx = find_index_locked(name);
        if (idx < 0) {
            out_err = "model '" + name + "' not found";
            return false;
        }
        const auto& ent = entries_[static_cast<size_t>(idx)];
        if (ent.in_flight_leases > 0 || (ent.ptr && ent.ptr->alive() && ent.ptr->is_busy())) {
            out_err = "cannot unload while requests are running";
            return false;
        }
        swapping_ = true;
    }
    SwapBarrierGuard swap_guard{mu_, swapping_, lease_cv_};
    auto& e = entries_[static_cast<size_t>(idx)];
    if (!e.ptr->unload(out_err)) return false;
    bool unloaded_non_active = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        e.parked = false;
        e.parked_mib = 0;
        unloaded_non_active = (idx != active_idx_);
    }
    if (unloaded_non_active) {
        budget_recompute_pending_.store(true);
        (void) recompute_active_cache_budget_swap_locked();
    }
    return true;
}

bool ModelRouter::sleep_model(const std::string& name, int64_t ram_keep_mib,
                              std::map<std::string, std::string>& out_kv, std::string& out_err) {
    std::lock_guard<std::mutex> swap_lk(swap_mu_);
    int idx = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        idx = find_index_locked(name);
        if (idx < 0) {
            out_err = "model '" + name + "' not found";
            return false;
        }
        const auto& ent = entries_[static_cast<size_t>(idx)];
        if (ent.in_flight_leases > 0 || (ent.ptr && ent.ptr->alive() && ent.ptr->is_busy())) {
            out_err = "SLEEP: not while requests are active";
            return false;
        }
        swapping_ = true;
    }
    SwapBarrierGuard swap_guard{mu_, swapping_, lease_cv_};
    auto& e = entries_[static_cast<size_t>(idx)];
    const auto rc = e.ptr->sleep_process(ram_keep_mib, out_kv, out_err);
    if (rc != EngineClient::ControlResult::Ok) return false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        e.parked = true;
        int64_t pmib = 0;
        if (auto it = out_kv.find("parked_mib"); it != out_kv.end()) {
            pmib = std::strtoll(it->second.c_str(), nullptr, 10);
        } else if (auto it2 = out_kv.find("ram_keep_mib"); it2 != out_kv.end()) {
            pmib = std::strtoll(it2->second.c_str(), nullptr, 10);
        } else if (auto it3 = out_kv.find("ram_mib"); it3 != out_kv.end()) {
            pmib = std::strtoll(it3->second.c_str(), nullptr, 10);
        } else if (auto it4 = out_kv.find("host_mib"); it4 != out_kv.end()) {
            pmib = std::strtoll(it4->second.c_str(), nullptr, 10);
        }
        if (pmib > 0) {
            e.parked_mib = pmib;
            e.last_known_ram_mib = std::max(e.last_known_ram_mib, e.parked_mib);
        }
    }
    return true;
}

bool ModelRouter::wake_model(const std::string& name, std::map<std::string, std::string>& out_kv, std::string& out_err) {
    std::lock_guard<std::mutex> swap_lk(swap_mu_);
    int idx = -1;
    int outgoing_idx = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        idx = find_index_locked(name);
        if (idx < 0) {
            out_err = "model '" + name + "' not found";
            return false;
        }
        if (active_idx_ >= 0 && active_idx_ != idx &&
            static_cast<size_t>(active_idx_) < entries_.size()) {
            const auto& outgoing = entries_[static_cast<size_t>(active_idx_)];
            if (outgoing.ptr && outgoing.ptr->alive() && !outgoing.ptr->asleep()) {
                if (outgoing.in_flight_leases > 0 || outgoing.ptr->is_busy()) {
                    out_err = "active model '" + outgoing.cfg.served_name + "' is busy; retry wake shortly";
                    return false;
                }
                outgoing_idx = active_idx_;
            }
        }
        swapping_ = true;
    }
    SwapBarrierGuard swap_guard{mu_, swapping_, lease_cv_};
    if (outgoing_idx >= 0) {
        if (!park_or_unload_swap_locked(outgoing_idx, out_err)) {
            return false;
        }
    }
    auto& e = entries_[static_cast<size_t>(idx)];
    const auto rc = e.ptr->wake_process(out_kv, out_err);
    if (rc != EngineClient::ControlResult::Ok) {
        // R1-03: rollback wake of the previous parked active model if target WAKE failed.
        if (outgoing_idx >= 0 && outgoing_idx != idx &&
            static_cast<size_t>(outgoing_idx) < entries_.size()) {
            auto& prev = entries_[static_cast<size_t>(outgoing_idx)];
            bool can_rollback = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                can_rollback = prev.parked && prev.ptr && prev.ptr->alive() && prev.ptr->asleep();
            }
            if (can_rollback) {
                std::map<std::string, std::string> rkv;
                std::string rerr;
                const auto rrc = prev.ptr->wake_process(rkv, rerr);
                if (rrc == EngineClient::ControlResult::Ok) {
                    std::lock_guard<std::mutex> lk(mu_);
                    prev.parked = false;
                    prev.parked_mib = 0;
                    active_idx_ = outgoing_idx;
                    moengine::log::info("moengine serve", "rolled back to previous model %s after wake failure",
                                        prev.cfg.served_name.c_str());
                }
            }
        }
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        e.parked = false;
        e.parked_mib = 0;
        active_idx_ = idx;
    }
    (void) recompute_active_cache_budget_swap_locked();
    return true;
}

ModelStatusRow ModelRouter::build_status_row_locked(size_t i, const std::string& variant_id,
                                                    const ResolvedModifier* mod) const {
    const auto& e = entries_[i];
    ModelStatusRow r;
    const std::string canonical = (e.ptr && !e.ptr->model_name().empty()) ? e.ptr->model_name() : e.cfg.served_name;
    r.id = variant_id.empty() ? canonical : variant_id;
    r.base_model = e.cfg.served_name.empty() ? canonical : e.cfg.served_name;
    r.model_path = e.cfg.model_path;
    r.aliases = e.cfg.aliases;
    for (const auto& sa : e.cfg.steering_aliases) {
        if (sa.alias.rfind(e.cfg.tag_separator, 0) == 0 && e.cfg.composable_tags) {
            r.aliases.push_back(r.base_model + sa.alias);
        } else {
            r.aliases.push_back(sa.alias);
        }
    }
    for (const auto& la : e.cfg.lora_aliases) {
        if (la.alias.rfind(e.cfg.tag_separator, 0) == 0 && e.cfg.composable_tags) {
            r.aliases.push_back(r.base_model + la.alias);
        } else {
            r.aliases.push_back(la.alias);
        }
    }
    if (mod) {
        if (!mod->steering_profile.empty()) r.modifiers.push_back("steer:" + mod->steering_profile);
        if (!mod->lora_adapter.empty()) r.modifiers.push_back("lora:" + mod->lora_adapter);
    }
    r.active = (static_cast<int>(i) == active_idx_);
    const bool ptr_live = e.ptr && e.ptr->alive() && e.ptr->ready();
    r.loaded = ptr_live && (r.active || e.owned != nullptr);
    r.asleep = e.ptr && e.ptr->asleep();
    r.park_enabled = e.cfg.park;
    r.parked_mib = e.parked_mib;

    if (r.active && ptr_live && e.ptr) {
        const auto info = e.ptr->info();
        e.cached_lossy = info.lossy;
        e.cached_effect_summary = info.effect_summary;
        r.lossy = info.lossy;
        r.effect_summary = info.effect_summary;
    } else if (e.cached_lossy.has_value()) {
        r.lossy = e.cached_lossy;
        r.effect_summary = e.cached_effect_summary;
    } else if (e.cfg.lossy.has_value()) {
        r.lossy = e.cfg.lossy;
        r.effect_summary = e.cfg.effect_summary;
    } else {
        bool has_xform_or_plugin = false;
        for (const auto& a : e.cfg.engine_args) {
            if (a == "--transform" || a.rfind("--transform=", 0) == 0 ||
                a == "--plugin" || a.rfind("--plugin=", 0) == 0) {
                has_xform_or_plugin = true;
                break;
            }
        }
        // Never silently report lossy:false for an unloaded --transform/--plugin variant without static metadata.
        r.lossy = has_xform_or_plugin ? std::nullopt : std::optional<bool>(false);
        r.effect_summary = e.cfg.effect_summary;
    }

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
    return r;
}

bool ModelRouter::resolve_variant_row(const std::string& requested_model, ModelStatusRow& out_row) const {
    std::lock_guard<std::mutex> lk(mu_);
    ResolvedModifier mod{};
    std::string tag_err;
    const int idx = find_index_locked(requested_model, &mod, &tag_err);
    if (idx < 0) return false;
    out_row = build_status_row_locked(static_cast<size_t>(idx), requested_model, &mod);
    return true;
}

std::vector<ModelStatusRow> ModelRouter::list_models() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<ModelStatusRow> rows;
    rows.reserve(entries_.size());
    for (size_t i = 0; i < entries_.size(); ++i) {
        rows.push_back(build_status_row_locked(i, "", nullptr));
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

bool ModelRouter::should_keep_running() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!external_mode_ && entries_.size() > 1) return true;
    if (swapping_) return true;
    for (const auto& e : entries_) {
        if (e.ptr && (e.ptr->alive() || e.ptr->unloaded_by_control())) return true;
    }
    return false;
}

}  // namespace moengine::program::serve_cpp
