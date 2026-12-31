// src/program/server/config.cpp - Config v2 + v1 migration parser and read-only validator.
#include "config.hpp"
#include "moengine/program/ram_budget.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace moengine::program::serve_cpp {

namespace {

std::string basename_label(const std::string& path) {
    if (path.empty()) return "moengine";
    size_t end = path.size();
    while (end > 1 && (path[end - 1] == '/' || path[end - 1] == '\\')) --end;
    const size_t slash = path.find_last_of("/\\", end - 1);
    return (slash == std::string::npos) ? path.substr(0, end) : path.substr(slash + 1, end - slash - 1);
}

std::string resolve_rel_path(const std::string& val, const std::string& base_dir) {
    if (val.empty() || base_dir.empty()) return val;
    if (val.find("://") != std::string::npos) return val;
    std::filesystem::path p(val);
    if (p.is_absolute()) return val;
    // Leave bare HF repo IDs like "org/repo" untouched if no local relative path exists.
    std::filesystem::path joined = std::filesystem::path(base_dir) / p;
    std::error_code ec;
    if (std::filesystem::exists(joined, ec)) return joined.lexically_normal().string();
    return val;
}

std::string resolve_rel_fs_path(const std::string& val, const std::string& base_dir) {
    if (val.empty() || base_dir.empty()) return val;
    if (val.find("://") != std::string::npos) return val;
    std::filesystem::path p(val);
    if (p.is_absolute()) return val;
    return (std::filesystem::path(base_dir) / p).lexically_normal().string();
}

bool valid_modifier_ident(std::string_view s) {
    if (s.empty() || s.size() > 128) return false;
    for (unsigned char c : s) {
        if (c <= 0x20 || c >= 0x7f || c == '=') return false;
    }
    return true;
}

std::string norm_config_key(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (c == '_') out.push_back('-');
        else out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    while (out.rfind("--", 0) == 0) out.erase(0, 2);
    return out;
}

bool parse_modifier_alias_spec(const std::string& spec, std::string& out_alias, std::string& out_target,
                               double& out_val, double min_v, double max_v, std::string& err) {
    const size_t eq = spec.find('=');
    if (eq == std::string::npos || eq == 0 || eq + 1 >= spec.size()) {
        err = "invalid alias spec '" + spec + "' (expected ALIAS=TARGET[@SCALE])";
        return false;
    }
    out_alias = spec.substr(0, eq);
    std::string rhs = spec.substr(eq + 1);
    out_val = 1.0;
    if (const size_t at = rhs.find('@'); at != std::string::npos) {
        out_target = rhs.substr(0, at);
        const std::string vs = rhs.substr(at + 1);
        char* ep = nullptr;
        out_val = std::strtod(vs.c_str(), &ep);
        if (!ep || *ep != '\0' || !std::isfinite(out_val) || out_val < min_v || out_val > max_v) {
            err = "invalid modifier strength in '" + spec + "'";
            return false;
        }
    } else {
        out_target = rhs;
    }
    if (!valid_modifier_ident(out_target)) {
        err = "invalid modifier target '" + out_target + "' in alias spec";
        return false;
    }
    return true;
}

void append_engine_flag_from_json(const std::string& raw_key, const moengine::Json& val, const std::string& base_dir,
                                  std::vector<std::string>& args) {
    const std::string key = norm_config_key(raw_key);
    if (val.is_null()) return;

    // `vision` maps frontend mode strings ("dynamic", "dynamic-ssd", "off", "external") to engine flags.
    if (key == "vision") {
        if (val.is_bool()) {
            if (val.b) args.push_back("--vision");
            return;
        }
        if (val.is_string()) {
            const std::string mode = norm_config_key(val.s);
            if (mode == "dynamic" || mode == "on" || mode == "in-engine") {
                args.push_back("--vision");
            } else if (mode == "dynamic-ssd") {
                args.push_back("--vision-ssd");
            } else if (mode == "external" || mode == "gpu" || mode == "cpu") {
                args.push_back("--vision-external");
            }
        }
        return;
    }

    // Normalize legacy v1 flag aliases cleanly.
    std::string flag = "--" + key;
    if (key == "context") flag = "--max-model-len";
    if (key == "plugins") flag = "--plugin";

    if (val.is_bool()) {
        if (key == "grammar") {
            args.push_back("--grammar");
            args.push_back(val.b ? "on" : "off");
        } else if (val.b) {
            args.push_back(flag);
        } else if (key == "enable-prefix-caching") {
            args.push_back("--disable-prefix-caching");
        } else if (key == "greedy") {
            args.push_back("--no-greedy");
        }
        return;
    }
    if (val.is_int()) {
        args.push_back(flag);
        args.push_back(std::to_string(val.i64()));
        return;
    }
    if (val.is_number()) {
        std::ostringstream ss;
        ss << val.as_double();
        args.push_back(flag);
        args.push_back(ss.str());
        return;
    }
    if (val.is_string()) {
        std::string s = val.s;
        if (key == "dflash2-dir" || key == "vision-dir" || key == "conversation-cache-dir" ||
            key == "conversation-cache-tmpfs-dir" || key == "plugin" || key == "plugins") {
            s = resolve_rel_path(s, base_dir);
        }
        args.push_back(flag);
        args.push_back(s);
        return;
    }
    if (val.is_array()) {
        for (const auto& el : val.items) {
            append_engine_flag_from_json(key, el, base_dir, args);
        }
    }
}

bool is_server_meta_key(const std::string& raw_k) {
    const std::string k = norm_config_key(raw_k);
    static const char* const kMeta[] = {
        "version", "server", "engine", "models",
        "model", "name", "alias", "served-model-name", "park", "park-ram-mib",
        "max-queued", "max-queue", "queue-timeout", "args", "steering-alias", "lora-alias",
        "composable-tags", "tag-separator", "lossy", "effect-summary",
        "fit-max-tokens", "idle-sleep", "idle-unload", "min-free-vram-mib",
        "reasoning-effort", "reasoning-budget-tokens", "thinking-loop-tokens", "answer-room",
        "temperature", "top-p", "top-k", "min-p", "presence-penalty", "frequency-penalty",
        "repetition-penalty", "penalty-last-n", "video-max-tokens", "priority", "decay-tau-s",
        "chat-template", "hub", "download-dir", "revision",
        "host", "port", "api-key", "api-key-file", "allowed-host", "cors-origin",
        "dashboard-insecure", "web-dir", "image-dir", "model-cache-mib",
    };
    for (const char* m : kMeta) {
        if (k == m) return true;
    }
    return false;
}

}  // namespace

bool is_unsupported_vllm_flag(const std::string& flag, std::string& err) {
    static const char* const kUnsupported[] = {
        "--tensor-parallel-size", "--tool-call-parser", "--reasoning-parser",
        "--kv-cache-memory-bytes", "--max-num-batched-tokens",
        "--kv-offloading-backend", "--kv-offloading-size",
    };
    for (const char* u : kUnsupported) {
        if (flag == u || flag.rfind(std::string(u) + "=", 0) == 0) {
            err = std::string(u) + " is not supported; this canonical vLLM option is not implemented";
            return true;
        }
    }
    return false;
}

bool parse_serve_config_json(const std::string& json_text, const std::string& base_dir,
                             ServeConfig& out, std::string& err) {
    moengine::Json root;
    if (!moengine::parse_json(json_text, root, err) || !root.is_object()) {
        if (err.empty()) err = "config file must be a JSON object";
        return false;
    }

    if (const moengine::Json* ver = root.get("version"); ver && !ver->is_null()) {
        if (!ver->is_int() || (ver->i64() != 1 && ver->i64() != 2)) {
            err = "config version must be 1 or 2";
            return false;
        }
        out.version = static_cast<int>(ver->i64());
    }

    const moengine::Json* srv_sec = root.get("server");
    if (srv_sec && !srv_sec->is_null() && !srv_sec->is_object()) {
        err = "config 'server' section must be a JSON object";
        return false;
    }
    auto get_srv = [&](const char* key) -> const moengine::Json* {
        if (srv_sec && srv_sec->is_object()) {
            if (const moengine::Json* v = srv_sec->get(key)) return v;
        }
        return root.get(key);
    };

    if (const moengine::Json* h = get_srv("host"); h && h->is_string()) out.host = h->s;
    if (const moengine::Json* p = get_srv("port"); p && !p->is_null()) {
        if (!p->is_int() || p->i64() < 0 || p->i64() > 65535) {
            err = "config port must be an integer in 0..65535";
            return false;
        }
        out.port = static_cast<int>(p->i64());
    }
    if (const moengine::Json* ak = get_srv("api-key"); ak && ak->is_string()) out.api_key = ak->s;
    if (const moengine::Json* akf = get_srv("api-key-file"); akf && akf->is_string()) {
        out.api_key_file = resolve_rel_fs_path(akf->s, base_dir);
    }
    if (const moengine::Json* di = get_srv("dashboard-insecure"); di && di->is_bool()) {
        out.dashboard_insecure = di->b;
    }
    if (const moengine::Json* wd = get_srv("web-dir"); wd && wd->is_string()) {
        out.web_dir = resolve_rel_fs_path(wd->s, base_dir);
    }
    if (const moengine::Json* id = get_srv("image-dir"); id && id->is_string()) {
        out.image_dir = resolve_rel_fs_path(id->s, base_dir);
    }
    if (const moengine::Json* hb = get_srv("hub"); hb && hb->is_string()) out.hub = hb->s;
    if (const moengine::Json* dd = get_srv("download-dir"); dd && dd->is_string()) {
        out.download_dir = resolve_rel_fs_path(dd->s, base_dir);
    }
    if (const moengine::Json* rv = get_srv("revision"); rv && rv->is_string()) out.revision = rv->s;
    if (const moengine::Json* mq = get_srv("max-queued") ? get_srv("max-queued") : get_srv("max-queue");
        mq && !mq->is_null()) {
        if (!mq->is_int() || mq->i64() < 1 || mq->i64() > 1000000) {
            err = "config max-queued must be an integer in 1..1000000";
            return false;
        }
        out.max_queued = static_cast<int>(mq->i64());
        out.max_queued_given = true;
    }
    if (const moengine::Json* st = get_srv("startup-timeout-ms"); st && !st->is_null()) {
        if (!st->is_int() || st->i64() < 1000 || st->i64() > 3600000) {
            err = "config startup-timeout-ms must be an integer in 1000..3600000";
            return false;
        }
        out.startup_timeout_ms = static_cast<int>(st->i64());
    }
    if (const moengine::Json* ru = get_srv("ram-utilization"); ru && !ru->is_null()) {
        if (!ru->is_number() || !std::isfinite(ru->as_double()) || ru->as_double() <= 0.0 || ru->as_double() > 1.0) {
            err = "config ram-utilization must be in (0, 1]";
            return false;
        }
        out.ram_utilization = ru->as_double();
    }
    if (const moengine::Json* mcm = get_srv("model-cache-mib"); mcm && !mcm->is_null()) {
        if (!mcm->is_int() || mcm->i64() < 0) {
            err = "config model-cache-mib must be a non-negative integer";
            return false;
        }
        out.model_cache_mib = mcm->i64();
    }
    if (const moengine::Json* rf = get_srv("ram-reserve-mib"); rf && !rf->is_null()) {
        if (!rf->is_int() || rf->i64() < 0) {
            err = "config ram-reserve-mib must be a non-negative integer";
            return false;
        }
        if (out.ram_utilization > 0.0) {
            err = "config cannot set both ram-utilization and ram-reserve-mib";
            return false;
        }
        out.ram_floor_mib = rf->i64();
    }
    auto read_str_or_arr = [](const moengine::Json* v, std::vector<std::string>& dst) {
        if (!v) return;
        if (v->is_string() && !v->s.empty()) dst.push_back(v->s);
        else if (v->is_array()) {
            for (const auto& el : v->items) {
                if (el.is_string() && !el.s.empty()) dst.push_back(el.s);
            }
        }
    };
    read_str_or_arr(get_srv("allowed-host"), out.allowed_hosts);
    read_str_or_arr(get_srv("cors-origin"), out.cors_origins);

    // Collect shared top-level `engine` defaults (v2) with ordered override support.
    std::vector<std::pair<std::string, moengine::Json>> shared_engine_kv;
    bool shared_fit_max_tokens = false;
    bool shared_park = true;
    int64_t shared_park_ram_mib = -1;
    if (const moengine::Json* eng = root.get("engine"); eng && !eng->is_null()) {
        if (!eng->is_object()) {
            err = "config 'engine' section must be a JSON object";
            return false;
        }
        for (const auto& [raw_k, v] : eng->members) {
            const std::string k = norm_config_key(raw_k);
            std::string uerr;
            if (is_unsupported_vllm_flag("--" + k, uerr)) {
                err = uerr;
                return false;
            }
            if (k == "gpu-memory-utilization" && v.is_number()) {
                if (v.as_double() <= 0.0 || v.as_double() > 1.0) {
                    err = "gpu-memory-utilization must be in (0, 1]";
                    return false;
                }
            }
            if (k == "ram-utilization" && v.is_number()) {
                if (v.as_double() <= 0.0 || v.as_double() > 1.0) {
                    err = "ram-utilization must be in (0, 1]";
                    return false;
                }
                if (out.ram_floor_mib > 0) {
                    err = "config cannot set both ram-utilization and ram-reserve-mib";
                    return false;
                }
                out.ram_utilization = v.as_double();
                continue;
            }
            if (k == "fit-max-tokens" && v.is_bool()) {
                shared_fit_max_tokens = v.b;
                continue;
            }
            if (k == "park" && v.is_bool()) {
                shared_park = v.b;
                continue;
            }
            if (k == "park-ram-mib" && v.is_int() && v.i64() >= 0) {
                shared_park_ram_mib = v.i64();
                continue;
            }
            if (is_server_meta_key(k)) continue;
            shared_engine_kv.emplace_back(k, v);
        }
    }

    auto parse_one_model = [&](const moengine::Json& mobj) -> bool {
        if (!mobj.is_object()) {
            err = "config models[] entries must be JSON objects";
            return false;
        }
        const moengine::Json* mp = mobj.get("model");
        if (!mp || !mp->is_string() || mp->s.empty()) {
            err = "each model entry requires a non-empty 'model' path";
            return false;
        }
        ModelEntryConfig m;
        m.model_path = resolve_rel_path(mp->s, base_dir);
        m.max_queued = out.max_queued;
        m.fit_max_tokens = shared_fit_max_tokens;
        m.park = shared_park;
        m.park_ram_mib = shared_park_ram_mib;
        if (const moengine::Json* sn = mobj.get("served-model-name"); sn && sn->is_string() && !sn->s.empty()) {
            m.served_name = sn->s;
        } else if (const moengine::Json* nm = mobj.get("name"); nm && nm->is_string() && !nm->s.empty()) {
            m.served_name = nm->s;
        } else if (const moengine::Json* al = mobj.get("alias"); al && al->is_string() && !al->s.empty()) {
            m.served_name = al->s;
        } else {
            m.served_name = basename_label(m.model_path);
        }
        read_str_or_arr(mobj.get("alias"), m.aliases);
        if (const moengine::Json* pk = mobj.get("park"); pk && pk->is_bool()) m.park = pk->b;
        if (const moengine::Json* fm = mobj.get("fit-max-tokens"); fm && fm->is_bool()) m.fit_max_tokens = fm->b;
        if (const moengine::Json* pr = mobj.get("park-ram-mib"); pr && pr->is_int() && pr->i64() >= 0) m.park_ram_mib = pr->i64();
        if (const moengine::Json* prio = mobj.get("priority"); prio && prio->is_number() && prio->as_double() > 0.0) {
            m.priority = prio->as_double();
        }
        if (const moengine::Json* tau = mobj.get("decay_tau_s") ? mobj.get("decay_tau_s") : mobj.get("decay-tau-s");
            tau && tau->is_number() && tau->as_double() >= 1.0) {
            m.decay_tau_s = tau->as_double();
        }
        bool model_max_queued_given = false;
        if (const moengine::Json* mq = mobj.get("max-queued") ? mobj.get("max-queued") : mobj.get("max-queue");
            mq && !mq->is_null()) {
            if (!mq->is_int() || mq->i64() < 1 || mq->i64() > 1000000) {
                err = "model max-queued must be an integer in 1..1000000";
                return false;
            }
            m.max_queued = static_cast<int>(mq->i64());
            model_max_queued_given = true;
        }

        // Steering & LoRA aliases
        std::vector<std::string> steer_specs;
        read_str_or_arr(mobj.get("steering-alias"), steer_specs);
        for (const auto& s : steer_specs) {
            SteeringAlias sa;
            if (!parse_modifier_alias_spec(s, sa.alias, sa.profile, sa.alpha, -4.0, 4.0, err)) return false;
            m.steering_aliases.push_back(std::move(sa));
        }
        std::vector<std::string> lora_specs;
        read_str_or_arr(mobj.get("lora-alias"), lora_specs);
        for (const auto& s : lora_specs) {
            LoraAlias la;
            if (!parse_modifier_alias_spec(s, la.alias, la.adapter, la.scale, 0.0, 4.0, err)) return false;
            m.lora_aliases.push_back(std::move(la));
        }
        if (const moengine::Json* ct = mobj.get("composable-tags"); ct && ct->is_bool()) {
            m.composable_tags = ct->b;
        }
        if (const moengine::Json* ts = mobj.get("tag-separator"); ts && ts->is_string() && !ts->s.empty()) {
            m.tag_separator = ts->s;
        }
        if (const moengine::Json* lv = mobj.get("lossy"); lv && lv->is_bool()) {
            m.lossy = lv->b;
        }
        if (const moengine::Json* es = mobj.get("effect-summary"); es && es->is_string()) {
            m.effect_summary = es->s;
        }

        // Merge shared engine keys with per-model overrides (model entry wins over shared engine).
        std::vector<std::pair<std::string, moengine::Json>> merged_kv = shared_engine_kv;
        for (const auto& [raw_k, v] : mobj.members) {
            const std::string k = norm_config_key(raw_k);
            if (is_server_meta_key(k)) continue;
            std::string uerr;
            if (is_unsupported_vllm_flag("--" + k, uerr)) {
                err = uerr;
                return false;
            }
            bool replaced = false;
            for (auto& [ek, ev] : merged_kv) {
                if (ek == k || (ek == "max-running" && k == "max-num-seqs") ||
                    (ek == "max-num-seqs" && k == "max-running")) {
                    ek = k;
                    ev = v;
                    replaced = true;
                    break;
                }
            }
            if (!replaced) merged_kv.emplace_back(k, v);
        }
        int64_t merged_max_seqs = 0;
        for (const auto& [k, v] : merged_kv) {
            if ((k == "max-num-seqs" || k == "max-running") && !v.is_null()) {
                if (!v.is_int() || v.i64() < 0 || v.i64() > 100000) {
                    err = "config " + k + " must be an integer in 0..100000";
                    return false;
                }
                merged_max_seqs = v.i64();
            }
            append_engine_flag_from_json(k, v, base_dir, m.engine_args);
        }
        if (!out.max_queued_given && !model_max_queued_given && merged_max_seqs > 0) {
            const int64_t scaled = std::min<int64_t>(1000000, std::max<int64_t>(64, merged_max_seqs * 8));
            m.max_queued = static_cast<int>(scaled);
        }
        if (const moengine::Json* extra = mobj.get("args"); extra && extra->is_array()) {
            for (const auto& el : extra->items) {
                if (el.is_string()) {
                    std::string uerr;
                    if (is_unsupported_vllm_flag(el.s, uerr)) {
                        err = uerr;
                        return false;
                    }
                    m.engine_args.push_back(el.s);
                }
            }
        }
        out.models.push_back(std::move(m));
        return true;
    };

    if (const moengine::Json* models = root.get("models"); models && !models->is_null()) {
        if (!models->is_array() || models->items.empty()) {
            err = "config 'models' must be a non-empty array";
            return false;
        }
        for (const auto& entry : models->items) {
            if (!parse_one_model(entry)) return false;
        }
    } else if (root.get("model")) {
        // v1 single-model config migration
        if (!parse_one_model(root)) return false;
    } else {
        err = "config must contain 'models' (v2) or 'model' (v1)";
        return false;
    }

    // Reject duplicate served_name and colliding aliases across models[] while allowing shared model_path.
    std::vector<std::string> seen_names;
    auto claim_name = [&](const std::string& nm, const char* kind) -> bool {
        if (nm.empty()) return true;
        if (std::find(seen_names.begin(), seen_names.end(), nm) != seen_names.end()) {
            err = std::string("config: duplicate ") + kind + " '" + nm + "' across models[] entries";
            return false;
        }
        seen_names.push_back(nm);
        return true;
    };
    for (const auto& m : out.models) {
        if (!claim_name(m.served_name, "served-model-name")) return false;
        for (const auto& al : m.aliases) {
            if (al != m.served_name && !claim_name(al, "alias")) return false;
        }
        for (const auto& sa : m.steering_aliases) {
            if (sa.alias.rfind(m.tag_separator, 0) != 0 && !claim_name(sa.alias, "steering-alias")) return false;
        }
        for (const auto& la : m.lora_aliases) {
            if (la.alias.rfind(m.tag_separator, 0) != 0 && !claim_name(la.alias, "lora-alias")) return false;
        }
    }

    return true;
}

bool load_serve_config_file(const std::string& path, ServeConfig& out, std::string& err) {
    std::ifstream ifs(path);
    if (!ifs) {
        err = "cannot open config file '" + path + "'";
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string base_dir;
    std::error_code ec;
    const auto p = std::filesystem::path(path).parent_path();
    if (!p.empty()) base_dir = p.string();
    return parse_serve_config_json(ss.str(), base_dir, out, err);
}

void finalize_ram_budgets(ServeConfig& cfg, int64_t total_host_ram_mib) {
    if (cfg.ram_utilization > 0.0 && total_host_ram_mib > 0) {
        moengine::program::RamBudgetInput rin{};
        rin.total_ram_bytes = static_cast<uint64_t>(total_host_ram_mib) << 20;
        rin.ram_utilization = cfg.ram_utilization;
        rin.multi_model_count = std::max<int64_t>(1, static_cast<int64_t>(cfg.models.size()));
        const moengine::program::RamBudgetPlan rplan = moengine::program::resolve_ram_budget(rin);
        if (rplan.applied) {
            if (cfg.ram_floor_mib <= 0) cfg.ram_floor_mib = rplan.ram_floor_mib;
            if (cfg.model_cache_mib <= 0) {
                cfg.model_cache_mib = static_cast<int64_t>(rplan.usable_ram_mib);
            }
            return;
        }
        const int64_t floor_mib = std::max<int64_t>(
            512, static_cast<int64_t>(std::ceil(static_cast<double>(total_host_ram_mib) * (1.0 - cfg.ram_utilization))));
        if (cfg.ram_floor_mib <= 0) cfg.ram_floor_mib = floor_mib;
        if (cfg.model_cache_mib <= 0) {
            cfg.model_cache_mib = std::max<int64_t>(0, total_host_ram_mib - cfg.ram_floor_mib);
        }
    } else if (cfg.model_cache_mib > 0 && cfg.ram_floor_mib <= 0) {
        cfg.ram_floor_mib = 4096;
    }
}

}  // namespace moengine::program::serve_cpp
