// src/program/server/routes_dashboard.cpp - status, Prometheus metrics, logs/state SSE, monitor, and WebUI static routes.
#include "http_server.hpp"
#include "http_internal.hpp"

#include "dialect.hpp"
#include "moengine/json.hpp"
#include "moengine/log.hpp"
#include "moengine/platform/memory.hpp"
#include "moengine/platform/system.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <unordered_set>

namespace moengine::program::serve_cpp {

namespace {

double unix_now_d() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

std::string trim_csv_field(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

double parse_smi_double(const std::string& s) {
    const std::string t = trim_csv_field(s);
    if (t.empty() || t == "N/A" || t == "[N/A]" || t == "[Not Supported]") return 0.0;
    char* endp = nullptr;
    const double v = std::strtod(t.c_str(), &endp);
    return (endp && endp != t.c_str() && std::isfinite(v)) ? v : 0.0;
}

std::string norm_pci_bus(const std::string& raw) {
    std::string s;
    for (char c : raw) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
    }
    // nvidia-smi emits 8-hex-digit domain (`00000000:01:00.0`), CUDA emits 4-hex-digit (`0000:01:00.0`).
    if (s.size() > 12 && s.rfind("0000", 0) == 0) {
        const size_t colon = s.find(':');
        if (colon != std::string::npos && colon > 4) {
            s.erase(0, colon - 4);
        }
    }
    return s;
}

std::string url_decode_param(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            const int hi = hex(in[i + 1]);
            const int lo = hex(in[i + 2]);
            if (hi >= 0 && lo >= 0) {
                const char ch = static_cast<char>((hi << 4) | lo);
                if (ch != '\0') out.push_back(ch);
                i += 2;
                continue;
            }
        }
        out.push_back(in[i] == '+' ? ' ' : in[i]);
    }
    return out;
}

bool query_param(const std::string& target, const std::string& key, std::string& out_val) {
    const size_t q = target.find('?');
    if (q == std::string::npos) return false;
    const std::string qs = target.substr(q + 1);
    size_t p = 0;
    while (p < qs.size()) {
        const size_t amp = qs.find('&', p);
        const std::string kv = (amp == std::string::npos) ? qs.substr(p) : qs.substr(p, amp - p);
        const size_t eq = kv.find('=');
        if (eq != std::string::npos && kv.substr(0, eq) == key) {
            out_val = url_decode_param(kv.substr(eq + 1));
            return true;
        }
        if (amp == std::string::npos) break;
        p = amp + 1;
    }
    return false;
}

bool ends_with(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool is_scale_tensor(const std::string& name) {
    static const char* const kSufs[] = {
        "_scale", "_scales", "_scale_inv", "_scale_2",
        ".scale", ".scales", ".scale_inv", ".scale_2",
        ".qscale_weight", "_qscale_weight", ".qscale_act", "_qscale_act",
    };
    for (const char* suf : kSufs) {
        if (ends_with(name, suf)) return true;
    }
    return false;
}

std::vector<std::string> scale_base_candidates(const std::string& name) {
    static const char* const kSufs[] = {
        "_scale_2", "_scale_inv", "_scales", "_scale",
        ".scale_2", ".scale_inv", ".scales", ".scale",
        ".qscale_weight", "_qscale_weight",
    };
    for (const char* suf : kSufs) {
        if (ends_with(name, suf)) {
            const std::string stem = name.substr(0, name.size() - std::strlen(suf));
            return {stem, stem + ".weight"};
        }
    }
    return {};
}

bool has_companion_in(const std::string& name, const std::unordered_set<std::string>& keys) {
    auto has = [&](const std::string& c) { return keys.find(c) != keys.end(); };
    if (has(name + "_scale") || has(name + "_scales") || has(name + "_scale_inv") ||
        has(name + ".qscale_weight") || has(name + "_qscale_weight")) {
        return true;
    }
    if (ends_with(name, ".weight")) {
        const std::string stem = name.substr(0, name.size() - 7);
        if (has(stem + ".weight_scale") || has(stem + ".weight_scales") || has(stem + ".weight_scale_inv") ||
            has(stem + ".scales") || has(stem + ".qscale_weight")) {
            return true;
        }
    }
    return false;
}

bool read_safetensors_header(const std::filesystem::path& shard, moengine::Json& out) {
    std::ifstream fp(shard, std::ios::binary);
    if (!fp) return false;
    unsigned char raw_len[8];
    if (!fp.read(reinterpret_cast<char*>(raw_len), 8)) return false;
    uint64_t n = 0;
    for (int i = 0; i < 8; ++i) n |= (static_cast<uint64_t>(raw_len[i]) << (8 * i));
    if (n == 0 || n > (64ull << 20)) return false;
    std::string buf(static_cast<size_t>(n), '\0');
    if (!fp.read(buf.data(), static_cast<std::streamsize>(n))) return false;
    std::string jerr;
    return moengine::parse_json(buf, out, jerr) && out.is_object();
}

}  // namespace

moengine::Json HttpServer::safetensors_summary_json(const std::string& model_path) {
    if (model_path.empty()) return moengine::Json::make_null();
    {
        std::lock_guard<std::mutex> lk(sf_mu_);
        if (auto it = safetensors_cache_.find(model_path); it != safetensors_cache_.end()) {
            return it->second;
        }
    }

    auto store = [&](moengine::Json val) {
        std::lock_guard<std::mutex> lk(sf_mu_);
        safetensors_cache_[model_path] = val;
        return val;
    };

    std::error_code ec;
    const std::filesystem::path dir(model_path);
    if (!std::filesystem::is_directory(dir, ec)) {
        return store(moengine::Json::make_null());
    }

    moengine::Json cfg = moengine::Json::make_object();
    std::string cfg_file;
    for (const char* cname : {"config.json", "params.json"}) {
        const auto cp = dir / cname;
        if (std::filesystem::is_regular_file(cp, ec)) {
            std::ifstream cf(cp);
            if (cf) {
                std::ostringstream ss;
                ss << cf.rdbuf();
                moengine::Json parsed;
                std::string jerr;
                if (moengine::parse_json(ss.str(), parsed, jerr) && parsed.is_object()) {
                    cfg = std::move(parsed);
                    cfg_file = cname;
                    break;
                }
            }
        }
    }

    std::vector<std::filesystem::path> shards;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (entry.path().extension() == ".safetensors") {
            shards.push_back(entry.path());
        }
    }
    if (shards.empty()) {
        return store(moengine::Json::make_null());
    }
    std::sort(shards.begin(), shards.end());

    int64_t disk_bytes = 0;
    std::vector<moengine::Json> headers;
    headers.reserve(shards.size());
    std::unordered_set<std::string> u8_keys;
    std::unordered_set<std::string> f8_keys;
    std::unordered_set<std::string> f32_scale_keys;

    for (const auto& sh : shards) {
        const auto sz = std::filesystem::file_size(sh, ec);
        if (!ec) disk_bytes += static_cast<int64_t>(sz);
        moengine::Json hdr;
        if (!read_safetensors_header(sh, hdr)) continue;
        for (const auto& [k, meta] : hdr.members) {
            if (k == "__metadata__" || !meta.is_object()) continue;
            const moengine::Json* dt = meta.get("dtype");
            if (!dt || !dt->is_string()) continue;
            if (dt->s == "U8") u8_keys.insert(k);
            else if (dt->s == "F8_E4M3" || dt->s == "F8_E5M2") f8_keys.insert(k);
            else if (dt->s == "F32" && is_scale_tensor(k)) f32_scale_keys.insert(k);
        }
        headers.push_back(std::move(hdr));
    }

    std::unordered_set<std::string> nvfp4_weights;
    std::unordered_set<std::string> mxfp4_weights;
    for (const auto& k : u8_keys) {
        if (is_scale_tensor(k)) continue;
        if (has_companion_in(k, f8_keys)) nvfp4_weights.insert(k);
        else if (has_companion_in(k, u8_keys) || has_companion_in(k, f32_scale_keys)) mxfp4_weights.insert(k);
    }

    int64_t total_params = 0;
    std::map<std::string, int64_t> by_dtype;
    for (const auto& hdr : headers) {
        for (const auto& [k, meta] : hdr.members) {
            if (k == "__metadata__" || !meta.is_object()) continue;
            const moengine::Json* dtv = meta.get("dtype");
            const std::string dtype = (dtv && dtv->is_string() && !dtv->s.empty()) ? dtv->s : "unknown";
            int64_t nbytes = 0;
            if (const moengine::Json* offs = meta.get("data_offsets");
                offs && offs->is_array() && offs->items.size() == 2 &&
                offs->items[0].is_int() && offs->items[1].is_int()) {
                const int64_t o0 = offs->items[0].i64();
                const int64_t o1 = offs->items[1].i64();
                if (o0 >= 0 && o1 >= o0) nbytes = o1 - o0;
            }

            std::string bucket = dtype;
            bool is_fp4_weight = false;
            if (nvfp4_weights.find(k) != nvfp4_weights.end()) {
                bucket = "NVFP4";
                is_fp4_weight = true;
            } else if (mxfp4_weights.find(k) != mxfp4_weights.end()) {
                bucket = "MXFP4";
                is_fp4_weight = true;
            } else if (is_scale_tensor(k)) {
                for (const auto& base : scale_base_candidates(k)) {
                    if (nvfp4_weights.find(base) != nvfp4_weights.end()) {
                        bucket = "NVFP4";
                        break;
                    }
                    if (mxfp4_weights.find(base) != mxfp4_weights.end()) {
                        bucket = "MXFP4";
                        break;
                    }
                }
            }
            {
                const __int128 sum = static_cast<__int128>(by_dtype[bucket]) + static_cast<__int128>(nbytes);
                if (sum >= 0 && sum <= static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
                    by_dtype[bucket] = static_cast<int64_t>(sum);
                }
            }

            if (is_scale_tensor(k)) continue;
            if (const moengine::Json* sh = meta.get("shape"); sh && sh->is_array() && !sh->items.empty()) {
                __int128 prod = 1;
                bool valid_shape = true;
                for (const auto& dim : sh->items) {
                    if (!dim.is_int() || dim.i64() < 0) {
                        valid_shape = false;
                        break;
                    }
                    if (dim.i64() == 0) {
                        prod = 0;
                        break;
                    }
                    if (prod > static_cast<__int128>(std::numeric_limits<int64_t>::max()) / dim.i64()) {
                        valid_shape = false;
                        break;
                    }
                    prod *= dim.i64();
                }
                if (valid_shape) {
                    if (is_fp4_weight) {
                        if (prod > static_cast<__int128>(std::numeric_limits<int64_t>::max()) / 2) {
                            valid_shape = false;
                        } else {
                            prod *= 2;
                        }
                    }
                    if (valid_shape) {
                        const __int128 next_tot = static_cast<__int128>(total_params) + prod;
                        if (next_tot <= static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
                            total_params = static_cast<int64_t>(next_tot);
                        }
                    }
                }
            }
        }
    }

    std::string arch;
    if (const moengine::Json* archs = cfg.get("architectures");
        archs && archs->is_array() && !archs->items.empty() && archs->items[0].is_string()) {
        arch = archs->items[0].s;
    } else if (const moengine::Json* mt = cfg.get("model_type"); mt && mt->is_string() && !mt->s.empty()) {
        arch = mt->s;
    } else if (const moengine::Json* tc = cfg.get("text_config"); tc && tc->is_object()) {
        if (const moengine::Json* tmt = tc->get("model_type"); tmt && tmt->is_string() && !tmt->s.empty()) {
            arch = tmt->s;
        }
    }
    if (arch.empty() && cfg_file == "params.json") {
        if (const moengine::Json* a = cfg.get("architecture"); a && a->is_string() && !a->s.empty()) {
            arch = a->s;
        } else if (cfg.get("n_layers") && cfg.get("dim")) {
            arch = cfg.get("moe") ? "MistralMoE" : "Mistral";
        }
    }

    int64_t layers = 0;
    if (const moengine::Json* lv = cfg.get("num_hidden_layers"); lv && lv->is_int()) layers = lv->i64();
    else if (const moengine::Json* nl = cfg.get("n_layers"); nl && nl->is_int()) layers = nl->i64();
    else if (const moengine::Json* tc = cfg.get("text_config"); tc && tc->is_object()) {
        if (const moengine::Json* tlv = tc->get("num_hidden_layers"); tlv && tlv->is_int()) layers = tlv->i64();
    }

    std::vector<std::pair<std::string, int64_t>> sorted_dt(by_dtype.begin(), by_dtype.end());
    std::sort(sorted_dt.begin(), sorted_dt.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });

    static const std::set<std::string> kQuantDominant = {"NVFP4", "MXFP4", "F8_E4M3", "F8_E5M2", "I4", "I8"};
    std::string dominant = sorted_dt.empty() ? "" : sorted_dt[0].first;
    std::string dtype_lbl;
    if (kQuantDominant.count(dominant)) {
        dtype_lbl = dominant;
    } else if (const moengine::Json* td = cfg.get("torch_dtype"); td && td->is_string() && !td->s.empty()) {
        dtype_lbl = td->s;
    } else if (const moengine::Json* d = cfg.get("dtype"); d && d->is_string() && !d->s.empty()) {
        dtype_lbl = d->s;
    } else {
        dtype_lbl = dominant.empty() ? "BF16" : dominant;
    }

    std::string params_str;
    if (total_params >= 1000000000LL) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1fB", static_cast<double>(total_params) / 1e9);
        params_str = buf;
    } else if (total_params >= 1000000LL) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.0fM", static_cast<double>(total_params) / 1e6);
        params_str = buf;
    } else if (total_params > 0) {
        params_str = std::to_string(total_params);
    }

    moengine::Json quants = moengine::Json::make_array();
    for (const auto& [dt, nb] : sorted_dt) {
        if (nb <= 0) continue;
        quants.items.push_back(moengine::Json::make_object({
            {"family", moengine::Json::make_string(dt)},
            {"dtype", moengine::Json::make_string(dt)},
            {"bytes", moengine::Json::make_int(nb)},
        }));
    }

    return store(moengine::Json::make_object({
        {"arch", arch.empty() ? moengine::Json::make_null() : moengine::Json::make_string(arch)},
        {"params", params_str.empty() ? moengine::Json::make_null() : moengine::Json::make_string(params_str)},
        {"layers", layers > 0 ? moengine::Json::make_int(layers) : moengine::Json::make_null()},
        {"shards", moengine::Json::make_int(static_cast<int64_t>(shards.size()))},
        {"dtype", moengine::Json::make_string(dtype_lbl)},
        {"disk_bytes", moengine::Json::make_int(disk_bytes)},
        {"layer_quants", std::move(quants)},
    }));
}

constexpr size_t kTelemetryHistoryLen = 60;
constexpr double kBestMaxReadTokS = 200000.0;

void HttpServer::sample_telemetry_once() {
    EngineClient& eng = active_engine_ref();
    const bool loaded = eng.ready() && eng.alive() && !eng.asleep();
    double dec = loaded ? eng.live_decode_tok_s() : 0.0;
    if (loaded) {
        if (dec > 0.0) {
            eng.clear_decode_latch();
        } else {
            dec = eng.consume_decode_latch_tok_s();
        }
    }
    const double pre = loaded ? eng.live_prefill_tok_s() : 0.0;
    std::lock_guard<std::mutex> lk(stats_mu_);
    hist_decode_.push_back(dec);
    if (hist_decode_.size() > kTelemetryHistoryLen) {
        hist_decode_.erase(hist_decode_.begin(),
                           hist_decode_.begin() + static_cast<std::ptrdiff_t>(hist_decode_.size() - kTelemetryHistoryLen));
    }
    hist_prefill_.push_back(pre);
    if (hist_prefill_.size() > kTelemetryHistoryLen) {
        hist_prefill_.erase(hist_prefill_.begin(),
                            hist_prefill_.begin() + static_cast<std::ptrdiff_t>(hist_prefill_.size() - kTelemetryHistoryLen));
    }
}

void HttpServer::telemetry_loop() {
    const int interval_ms = std::clamp(cfg_.telemetry_interval_ms, 50, 10000);
    while (running_.load()) {
        sample_telemetry_once();
        std::unique_lock<std::mutex> lk(telemetry_mu_);
        telemetry_cv_.wait_for(lk, std::chrono::milliseconds(interval_ms),
                               [&] { return !running_.load(); });
    }
}

void HttpServer::push_log(const std::string& line, const std::string& src, const std::string& lvl) {
    {
        std::lock_guard<std::mutex> lk(log_mu_);
        log_ring_.push_back(LogEntry{next_log_id_++, unix_now_d(), src, lvl, line});
        if (log_ring_.size() > 512) log_ring_.erase(log_ring_.begin());
    }
    log_cv_.notify_all();
}

void HttpServer::append_slot_tail(const std::string& req_id, const std::string& piece) {
    std::lock_guard<std::mutex> lk(stats_mu_);
    std::string& dst = slot_tails_[req_id];
    dst += piece;
    if (dst.size() > 512) {
        size_t cut = dst.size() - 512;
        while (cut < dst.size() && (static_cast<unsigned char>(dst[cut]) & 0xC0u) == 0x80u) ++cut;
        dst.erase(0, cut);
    }
    while (slot_tails_.size() > 32) slot_tails_.erase(slot_tails_.begin());
}

void HttpServer::record_monitor(const std::string& id, const std::string& path, int64_t prompt_toks,
                                int64_t comp_toks, const std::string& finish_reason,
                                int64_t cached_toks, double prompt_ms, double decode_ms,
                                const MonitorDetail* detail) {
    const int64_t p_toks = std::max<int64_t>(0, prompt_toks);
    const int64_t c_toks = std::clamp<int64_t>(cached_toks, 0, p_toks);
    const int64_t g_toks = std::max<int64_t>(0, comp_toks);
    const double p_ms = (std::isfinite(prompt_ms) && prompt_ms > 0.0) ? prompt_ms : 0.0;
    const double d_ms = (std::isfinite(decode_ms) && decode_ms > 0.0) ? decode_ms : 0.0;
    const int64_t now_s = unix_now_s();
    const int64_t fresh = std::max<int64_t>(0, p_toks - c_toks);
    const double pp_tps = (p_ms > 0.0 && fresh > 0) ? (1000.0 * static_cast<double>(fresh) / p_ms) : 0.0;
    const double tg_tps = (d_ms > 0.0 && g_toks > 0) ? (1000.0 * static_cast<double>(g_toks) / d_ms) : 0.0;
    const std::string mname = (detail && !detail->model.empty()) ? detail->model : active_engine_ref().model_name();

    total_requests_.fetch_add(1);
    total_prompt_tokens_.fetch_add(p_toks);
    total_cached_tokens_.fetch_add(c_toks);
    total_completion_tokens_.fetch_add(g_toks);
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        total_prompt_ms_ += p_ms;
        total_decode_ms_ += d_ms;
        if (g_toks >= 8 && tg_tps > best_decode_.tok_s) {
            best_decode_ = BestRecord{tg_tps, id, now_s, g_toks};
        }
        if (fresh >= 32 && pp_tps > 0.0 && pp_tps <= kBestMaxReadTokS && pp_tps > best_prefill_.tok_s) {
            best_prefill_ = BestRecord{pp_tps, id, now_s, 0};
        }
        if (!mname.empty()) {
            ModelTotals& mt = model_totals_[mname];
            ++mt.requests;
            mt.prompt += p_toks;
            mt.reused += c_toks;
            mt.written += g_toks;
            mt.prompt_ms += p_ms;
            mt.decode_ms += d_ms;
            if (tg_tps > mt.peak_dec) mt.peak_dec = tg_tps;
            if (pp_tps <= kBestMaxReadTokS && pp_tps > mt.peak_pre) mt.peak_pre = pp_tps;
        }
        MonitorRecord rec;
        rec.id = id;
        rec.path = path;
        rec.model = mname;
        rec.created = now_s;
        rec.prompt_tokens = p_toks;
        rec.cached_tokens = c_toks;
        rec.completion_tokens = g_toks;
        rec.prompt_ms = p_ms;
        rec.decode_ms = d_ms;
        rec.finish_reason = finish_reason;
        if (detail) {
            rec.http_status = detail->http_status;
            rec.input = detail->input;
            rec.reasoning = detail->reasoning;
            rec.output = detail->output;
            rec.tool_calls = detail->tool_calls;
            rec.tools = detail->tools;
        }
        monitor_ring_.push_back(std::move(rec));
        if (monitor_ring_.size() > 64) {
            monitor_ring_.erase(monitor_ring_.begin());
        }
    }

    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "%s %s pp=%lld (c=%lld) tg=%lld pp=%.1f/s tg=%.1f/s finish=%s",
                  id.c_str(), path.c_str(),
                  static_cast<long long>(p_toks), static_cast<long long>(c_toks), static_cast<long long>(g_toks),
                  pp_tps, tg_tps, finish_reason.c_str());
    moengine::log::info("moengine serve", "%s", msg);
    push_log(msg, "req", "info");
}

std::vector<HttpServer::GpuSnapshot> HttpServer::poll_gpu_snapshots() {
    std::lock_guard<std::mutex> lk(gpu_mu_);
    const auto now = std::chrono::steady_clock::now();
    const auto ttl = gpu_unavailable_ ? std::chrono::seconds(30) : std::chrono::seconds(2);
    if (gpu_poll_attempted_ && (now - gpu_last_poll_) < ttl) {
        return gpu_cache_;
    }
    gpu_poll_attempted_ = true;
    gpu_last_poll_ = now;

    const auto out = moengine::platform::capture_output(
        {"nvidia-smi",
         "--query-gpu=index,name,pci.bus_id,memory.used,memory.total,utilization.gpu,temperature.gpu,"
         "power.draw,enforced.power.limit,power.limit,power.max_limit",
         "--format=csv,noheader,nounits"},
        /*include_stderr=*/false);
    if (!out || out->empty()) {
        gpu_unavailable_ = true;
        return gpu_cache_;
    }
    gpu_unavailable_ = false;
    std::vector<GpuSnapshot> next;
    std::istringstream ss(*out);
    for (std::string line; std::getline(ss, line);) {
        if (trim_csv_field(line).empty()) continue;
        std::vector<std::string> cols;
        size_t pos = 0;
        while (pos <= line.size()) {
            const size_t c = line.find(',', pos);
            if (c == std::string::npos) {
                cols.push_back(trim_csv_field(line.substr(pos)));
                break;
            }
            cols.push_back(trim_csv_field(line.substr(pos, c - pos)));
            pos = c + 1;
        }
        if (cols.size() < 11) continue;
        GpuSnapshot g;
        g.index = std::atoi(cols[0].c_str());
        g.name = cols[1];
        g.bus_id = norm_pci_bus(cols[2]);
        g.mem_used = static_cast<int64_t>(std::llround(parse_smi_double(cols[3]) * 1048576.0));
        g.mem_total = static_cast<int64_t>(std::llround(parse_smi_double(cols[4]) * 1048576.0));
        g.util = parse_smi_double(cols[5]);
        g.temp = parse_smi_double(cols[6]);
        g.power = parse_smi_double(cols[7]);
        const double p_enf = parse_smi_double(cols[8]);
        const double p_lim = parse_smi_double(cols[9]);
        const double p_max = parse_smi_double(cols[10]);
        g.power_limit = (p_enf > 0.0) ? p_enf : ((p_lim > 0.0) ? p_lim : p_max);
        next.push_back(std::move(g));
    }
    if (!next.empty()) gpu_cache_ = std::move(next);
    return gpu_cache_;
}

moengine::Json HttpServer::build_status_json() {
    EngineClient& eng = active_engine_ref();
    PricingConfig p;
    int64_t vr = -1;
    double tot_p_ms = 0.0;
    double tot_d_ms = 0.0;
    BestRecord b_dec;
    BestRecord b_pre;
    std::vector<MonitorRecord> mon_copy;
    std::map<std::string, ModelTotals> mt_copy;
    std::vector<double> h_dec;
    std::vector<double> h_pre;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        const std::string cur_mid = eng.model_name();
        if (!cur_mid.empty() && !last_active_model_id_.empty() && cur_mid != last_active_model_id_) {
            best_decode_ = {};
            best_prefill_ = {};
            std::fill(hist_decode_.begin(), hist_decode_.end(), 0.0);
            std::fill(hist_prefill_.begin(), hist_prefill_.end(), 0.0);
        }
        if (!cur_mid.empty()) last_active_model_id_ = cur_mid;
        p = pricing_;
        vr = vram_reserve_mib_;
        tot_p_ms = total_prompt_ms_;
        tot_d_ms = total_decode_ms_;
        b_dec = best_decode_;
        b_pre = best_prefill_;
        mon_copy = monitor_ring_;
        mt_copy = model_totals_;
        h_dec = hist_decode_;
        h_pre = hist_prefill_;
    }

    const bool loaded = eng.ready() && eng.alive();
    const bool asleep = eng.asleep();
    const int active_sl = eng.active_slots();
    const int batch_sl = eng.batch_slots();
    const int q_depth = eng.queue_depth();
    const EngineInfo einf = eng.info_snapshot();
    const auto model_rows = router_->list_models();

    std::string live_state = "unloaded";
    if (loaded) {
        if (asleep) live_state = "asleep";
        else if (active_sl > 0) live_state = "generating";
        else live_state = "idle";
    }

    // WebUI models array + per-model leaderboard with cached .safetensors metadata.
    moengine::Json models_arr = moengine::Json::make_array();
    moengine::Json lb_arr = moengine::Json::make_array();
    int64_t sleeping_models_bytes = 0;
    for (const auto& r : model_rows) {
        const std::string st_val = r.loaded ? (r.asleep ? "asleep" : "loaded") : "unloaded";
        const moengine::Json sf = safetensors_summary_json(r.model_path);
        if (!r.active && r.parked_mib > 0) {
            sleeping_models_bytes += (r.parked_mib << 20);
        }
        models_arr.items.push_back(moengine::Json::make_object({
            {"id", moengine::Json::make_string(r.id)},
            {"status", moengine::Json::make_object({{"value", moengine::Json::make_string(st_val)}})},
            {"asleep", moengine::Json::make_bool(r.asleep)},
            {"loaded", moengine::Json::make_bool(r.loaded)},
            {"active", moengine::Json::make_bool(r.active)},
            {"parked_mib", r.parked_mib > 0 ? moengine::Json::make_int(r.parked_mib) : moengine::Json::make_null()},
            {"max_context", moengine::Json::make_int(r.context > 0 ? r.context : (r.active ? einf.context : 0))},
            {"safetensors", sf},
        }));

        const auto mt_it = mt_copy.find(r.id);
        const ModelTotals mt = (mt_it != mt_copy.end()) ? mt_it->second : ModelTotals{};
        const double avg_dec = (mt.decode_ms > 0.0 && mt.written > 0)
                                   ? (1000.0 * static_cast<double>(mt.written) / mt.decode_ms)
                                   : 0.0;
        lb_arr.items.push_back(moengine::Json::make_object({
            {"id", moengine::Json::make_string(r.id)},
            {"requests", moengine::Json::make_int(mt.requests)},
            {"prompt", moengine::Json::make_int(mt.prompt)},
            {"reused", moengine::Json::make_int(mt.reused)},
            {"written", moengine::Json::make_int(mt.written)},
            {"avgDec", moengine::Json::make_float(avg_dec)},
            {"peakDec", moengine::Json::make_float(mt.peak_dec)},
            {"peakPre", moengine::Json::make_float(mt.peak_pre)},
            {"promptS", moengine::Json::make_int(static_cast<int64_t>(std::llround(mt.prompt_ms / 1000.0)))},
            {"decodeS", moengine::Json::make_int(static_cast<int64_t>(std::llround(mt.decode_ms / 1000.0)))},
            {"safetensors", sf},
        }));
    }

    // WebUI slots array with live per-slot metrics.
    moengine::Json slots_arr = moengine::Json::make_array();
    bool any_prefill = false;
    bool any_decoding = false;
    double live_dec_sum = 0.0;
    if (loaded) {
        for (const auto& s : eng.slot_snapshots()) {
            const std::string st = s.admitting ? "prefill" : (s.active ? "decoding" : "idle");
            if (s.admitting) any_prefill = true;
            if (s.active && !s.admitting) {
                any_decoding = true;
                if (s.tok_s > 0.0) live_dec_sum += s.tok_s;
            }
            moengine::Json so = moengine::Json::make_object({
                {"id", moengine::Json::make_int(s.id)},
                {"is_processing", moengine::Json::make_bool(s.active)},
                {"state", moengine::Json::make_string(st)},
                {"n_ctx", moengine::Json::make_int(einf.context)},
                {"request_id", moengine::Json::make_int(static_cast<int64_t>(s.req_id))},
                {"req_id", moengine::Json::make_string(s.client_req_id)},
                {"endpoint", moengine::Json::make_string(s.endpoint)},
                {"path", moengine::Json::make_string(s.endpoint)},
                {"max_tokens", moengine::Json::make_int(s.max_tokens)},
                {"prompt_tokens", moengine::Json::make_int(s.prompt_tokens)},
                {"reused", moengine::Json::make_int(s.reused)},
                {"generated", moengine::Json::make_int(s.generated)},
                {"ctx_used", moengine::Json::make_int(s.ctx_used)},
            });
            if (s.admitting) {
                if (s.prefill_done > 0) so.members["prefill_done"] = moengine::Json::make_int(s.prefill_done);
                if (s.progress >= 0.0) so.members["progress"] = moengine::Json::make_float(s.progress);
            }
            if (s.tok_s > 0.0) so.members["tok_s"] = moengine::Json::make_float(s.tok_s);
            if (s.hit >= 0.0) so.members["hit"] = moengine::Json::make_float(s.hit);
            if (s.draft_len > 0.0) so.members["draft_len"] = moengine::Json::make_float(s.draft_len);
            if (s.drafts_offered > 0) {
                so.members["drafts_accepted"] = moengine::Json::make_int(s.drafts_accepted);
                so.members["drafts_offered"] = moengine::Json::make_int(s.drafts_offered);
            }
            slots_arr.items.push_back(std::move(so));
        }
    }
    if (loaded && !asleep) {
        if (any_decoding) live_state = "generating";
        else if (any_prefill) live_state = "reading";
        else live_state = "idle";
    }

    // Queued requests for Queue bar & modal.
    moengine::Json queue_arr = moengine::Json::make_array();
    for (const auto& q : eng.queue_snapshots()) {
        queue_arr.items.push_back(moengine::Json::make_object({
            {"id", moengine::Json::make_string(q.id)},
            {"endpoint", moengine::Json::make_string(q.endpoint)},
            {"prompt_tokens", moengine::Json::make_int(q.prompt_tokens)},
            {"waited_s", moengine::Json::make_float(q.waited_s)},
        }));
    }

    // WebUI recent requests (newest first, up to 32).
    moengine::Json reqs_arr = moengine::Json::make_array();
    for (auto it = mon_copy.rbegin(); it != mon_copy.rend() && reqs_arr.items.size() < 32; ++it) {
        const double dec_tps = (it->decode_ms > 0.0 && it->completion_tokens > 0)
                                   ? (1000.0 * static_cast<double>(it->completion_tokens) / it->decode_ms)
                                   : 0.0;
        reqs_arr.items.push_back(moengine::Json::make_object({
            {"id", moengine::Json::make_string(it->id)},
            {"monitor_id", moengine::Json::make_string(it->id)},
            {"time", moengine::Json::make_int(it->created)},
            {"path", moengine::Json::make_string(it->path)},
            {"endpoint", moengine::Json::make_string(it->path)},
            {"prompt_tokens", moengine::Json::make_int(it->prompt_tokens)},
            {"reused", moengine::Json::make_int(it->cached_tokens)},
            {"output_tokens", moengine::Json::make_int(it->completion_tokens)},
            {"prompt_ms", moengine::Json::make_float(it->prompt_ms)},
            {"decode_ms", moengine::Json::make_float(it->decode_ms)},
            {"decode_tok_s", dec_tps > 0.0 ? moengine::Json::make_float(dec_tps) : moengine::Json::make_null()},
            {"finish", moengine::Json::make_string(it->finish_reason)},
            {"http_status", moengine::Json::make_int(it->http_status)},
        }));
    }

    // Best records for WebUI peak gauges.
    moengine::Json best_obj = moengine::Json::make_object();
    if (b_dec.tok_s > 0.0) {
        best_obj.members["decode"] = moengine::Json::make_object({
            {"tok_s", moengine::Json::make_float(b_dec.tok_s)},
            {"id", moengine::Json::make_string(b_dec.id)},
            {"time", moengine::Json::make_int(b_dec.time)},
            {"output_tokens", moengine::Json::make_int(b_dec.output_tokens)},
        });
    }
    if (b_pre.tok_s > 0.0) {
        best_obj.members["prefill"] = moengine::Json::make_object({
            {"tok_s", moengine::Json::make_float(b_pre.tok_s)},
            {"id", moengine::Json::make_string(b_pre.id)},
            {"time", moengine::Json::make_int(b_pre.time)},
        });
    }

    // Host RAM + page cache + CPU + GPU telemetry with VRAM/RAM component splits.
    const uint64_t ram_tot = moengine::platform::effective_total_memory();
    const uint64_t ram_avail = moengine::platform::available_memory();
    const uint64_t ram_used = (ram_tot > ram_avail) ? (ram_tot - ram_avail) : 0;
    const uint64_t page_cache = moengine::platform::page_cache_memory();
    const double cpu_pct = moengine::platform::cpu_utilization_percent();

    const int64_t conv_bytes = std::max<int64_t>(einf.conv_bytes, std::max<int64_t>(0, einf.host_kv_used_mib) << 20);
    const int64_t ram_exp = std::min<int64_t>(static_cast<int64_t>(ram_used), std::max<int64_t>(0, einf.ram_experts_bytes));
    const int64_t ram_emb = std::max<int64_t>(0, einf.host_embedding_bytes);
    const int64_t ram_vis = std::max<int64_t>(0, einf.host_vision_bytes);
    const int64_t ram_known = ram_exp + ram_emb + ram_vis + conv_bytes + sleeping_models_bytes;
    const int64_t ram_other = std::max<int64_t>(0, static_cast<int64_t>(ram_used) - ram_known);

    moengine::Json ram_parts = moengine::Json::make_object({
        {"experts", moengine::Json::make_int(ram_exp)},
        {"page_cache", moengine::Json::make_int(static_cast<int64_t>(page_cache))},
        {"other", moengine::Json::make_int(ram_other)},
    });
    if (ram_emb > 0) ram_parts.members["embeddings"] = moengine::Json::make_int(ram_emb);
    if (ram_vis > 0) ram_parts.members["vision"] = moengine::Json::make_int(ram_vis);
    if (conv_bytes > 0) ram_parts.members["conversation"] = moengine::Json::make_int(conv_bytes);
    if (sleeping_models_bytes > 0) ram_parts.members["sleeping_models"] = moengine::Json::make_int(sleeping_models_bytes);
    if (einf.has_ram_pinned) ram_parts.members["pinned"] = moengine::Json::make_bool(einf.ram_pinned);

    const auto gpus = poll_gpu_snapshots();
    moengine::Json gpus_arr = moengine::Json::make_array();
    moengine::Json gpus_static_arr = moengine::Json::make_array();
    int64_t total_vram_experts = 0;
    int64_t total_vram_kv = -1;
    for (size_t gi = 0; gi < gpus.size(); ++gi) {
        const auto& g = gpus[gi];
        const CardInfo* card = nullptr;
        for (const auto& c : einf.cards) {
            if (!g.bus_id.empty() && norm_pci_bus(c.bus) == g.bus_id) {
                card = &c;
                break;
            }
        }
        if (!card && !einf.cards.empty() && (einf.cards.size() == gpus.size() || einf.cards.size() == 1)) {
            card = &einf.cards[gi < einf.cards.size() ? gi : 0];
        }

        const int64_t dense_b = (gi == 0 && einf.gpu_weight_bytes > 0) ? einf.gpu_weight_bytes : 0;
        const int64_t exp_b = card ? card->expert_bytes : (gi == 0 ? einf.expert_cache_bytes : 0);
        int64_t kv_b = card ? card->kv_bytes : (gi == 0 ? einf.kv_bytes : -1);
        if (kv_b < 0 && gi == 0 && einf.kv_bytes >= 0) kv_b = einf.kv_bytes;
        total_vram_experts += std::max<int64_t>(0, exp_b);
        if (kv_b >= 0) total_vram_kv = (total_vram_kv < 0 ? 0 : total_vram_kv) + kv_b;

        moengine::Json gobj = moengine::Json::make_object({
            {"index", moengine::Json::make_int(g.index)},
            {"name", moengine::Json::make_string(g.name)},
            {"mem_used", moengine::Json::make_int(g.mem_used)},
            {"mem_total", moengine::Json::make_int(g.mem_total)},
            {"util", moengine::Json::make_float(g.util)},
            {"temp", moengine::Json::make_float(g.temp)},
            {"power", moengine::Json::make_float(g.power)},
            {"power_limit", moengine::Json::make_float(g.power_limit)},
        });
        if (card) {
            gobj.members["expert_slots"] = moengine::Json::make_int(card->expert_slots);
            if (card->h2d_gbps > 0.0) gobj.members["h2d_gbps"] = moengine::Json::make_float(card->h2d_gbps);
        }
        if (loaded && !asleep && (dense_b > 0 || exp_b > 0 || kv_b >= 0)) {
            const int64_t kv_used = kv_b > 0 ? kv_b : 0;
            const int64_t other_b = std::max<int64_t>(0, g.mem_used - dense_b - exp_b - kv_used);
            moengine::Json vp = moengine::Json::make_object({
                {"experts", moengine::Json::make_int(exp_b)},
                {"other", moengine::Json::make_int(other_b)},
            });
            if (dense_b > 0) vp.members["dense_weights"] = moengine::Json::make_int(dense_b);
            if (kv_b >= 0) vp.members["kv"] = moengine::Json::make_int(kv_b);
            gobj.members["vram_parts"] = std::move(vp);
        }
        gpus_arr.items.push_back(std::move(gobj));
        gpus_static_arr.items.push_back(moengine::Json::make_object({
            {"index", moengine::Json::make_int(g.index)},
            {"name", moengine::Json::make_string(g.name)},
            {"bus", moengine::Json::make_string(g.bus_id)},
        }));
    }
    if (total_vram_experts <= 0) total_vram_experts = einf.expert_cache_bytes;
    if (total_vram_kv < 0) total_vram_kv = einf.kv_bytes;

    moengine::Json hw_obj = moengine::Json::make_object({
        {"ram_total", moengine::Json::make_int(static_cast<int64_t>(ram_tot))},
        {"ram_used", moengine::Json::make_int(static_cast<int64_t>(ram_used))},
        {"ram_cached", moengine::Json::make_int(static_cast<int64_t>(page_cache))},
        {"ram_parts", std::move(ram_parts)},
        {"gpus", std::move(gpus_arr)},
    });
    if (cpu_pct >= 0.0) hw_obj.members["cpu"] = moengine::Json::make_float(cpu_pct);

    moengine::Json eng_obj = moengine::Json::make_object({
        {"model", moengine::Json::make_string(eng.model_name())},
        {"max_context", moengine::Json::make_int(einf.context)},
        {"dialect", moengine::Json::make_string(dialect_name(eng.dialect()))},
        {"batch_slots", moengine::Json::make_int(batch_sl)},
        {"kv_free_tokens", moengine::Json::make_int(einf.kv_free_tokens)},
        {"kv_total_tokens", moengine::Json::make_int(einf.kv_total_tokens)},
        {"gpu_weight_bytes", moengine::Json::make_int(einf.gpu_weight_bytes)},
        {"vram_experts_bytes", moengine::Json::make_int(total_vram_experts)},
        {"host_weight_bytes", moengine::Json::make_int(einf.ram_experts_bytes)},
        {"host_embedding_bytes", moengine::Json::make_int(einf.host_embedding_bytes)},
        {"host_vision_bytes", moengine::Json::make_int(einf.host_vision_bytes)},
        {"ram_ledger", moengine::Json::make_object({
            {"usable_bytes", moengine::Json::make_int(std::max<int64_t>(0, einf.ram_ledger_usable_mib) << 20)},
            {"host_kv_used_bytes", moengine::Json::make_int(std::max<int64_t>(0, einf.host_kv_used_mib) << 20)},
            {"host_kv_budget_bytes", moengine::Json::make_int(std::max<int64_t>(0, einf.host_kv_budget_mib) << 20)},
            {"swap_preempt_bytes", moengine::Json::make_int(std::max<int64_t>(0, einf.swap_preempt_mib) << 20)},
        })},
    });
    if (!einf.kv_dtype.empty()) {
        eng_obj.members["kv"] = moengine::Json::make_string(einf.kv_dtype);
        eng_obj.members["kv_dtype"] = moengine::Json::make_string(einf.kv_dtype);
    }
    if (einf.spill_total > 0) {
        eng_obj.members["expert_total"] = moengine::Json::make_int(einf.spill_total);
        eng_obj.members["expert_slots"] = moengine::Json::make_int(einf.expert_slots);
    }
    if (total_vram_kv >= 0) {
        eng_obj.members["vram_kv_bytes"] = moengine::Json::make_int(total_vram_kv);
    }

    // 1 Hz scrolling oscilloscope history arrays (60 samples; app.js renders the last 28).
    moengine::Json dec_hist = moengine::Json::make_array();
    for (double v : h_dec) dec_hist.items.push_back(moengine::Json::make_float(v));
    moengine::Json pre_hist = moengine::Json::make_array();
    for (double v : h_pre) pre_hist.items.push_back(moengine::Json::make_float(v));

    const double cur_dec_tps = (loaded && !asleep && live_dec_sum > 0.0)
                                   ? (std::round(live_dec_sum * 10.0) / 10.0)
                                   : 0.0;
    const double cur_pre_tps = (loaded && !asleep) ? eng.live_prefill_tok_s() : 0.0;

    const int64_t tot_reqs = total_requests_.load();
    const int64_t tot_prompt = total_prompt_tokens_.load();
    const int64_t tot_cached = total_cached_tokens_.load();
    const int64_t tot_comp = total_completion_tokens_.load();

    return moengine::Json::make_object({
        {"status", moengine::Json::make_string(loaded ? (asleep ? "asleep" : "ok") : "unloaded")},
        {"frontend", moengine::Json::make_string("cpp")},
        {"model", moengine::Json::make_string(eng.model_name())},
        {"dialect", moengine::Json::make_string(dialect_name(eng.dialect()))},
        {"loaded", moengine::Json::make_bool(loaded)},
        {"asleep", moengine::Json::make_bool(asleep)},
        {"context", moengine::Json::make_int(einf.context)},
        {"batch_slots", moengine::Json::make_int(batch_sl)},
        {"active_slots", moengine::Json::make_int(active_sl)},
        {"queue_depth", moengine::Json::make_int(q_depth)},
        {"models_configured", moengine::Json::make_int(static_cast<int64_t>(router_->model_count()))},
        {"parked_models", moengine::Json::make_int(static_cast<int64_t>(router_->parked_count()))},
        {"vram_reserve_mib", vr >= 0 ? moengine::Json::make_int(vr) : moengine::Json::make_null()},
        {"models", std::move(models_arr)},
        {"leaderboard", std::move(lb_arr)},
        {"slots", std::move(slots_arr)},
        {"engine", std::move(eng_obj)},
        {"live", moengine::Json::make_object({
            {"state", moengine::Json::make_string(live_state)},
            {"queued", moengine::Json::make_int(q_depth)},
            {"queue", std::move(queue_arr)},
            {"slots", moengine::Json::make_object({
                {"total", moengine::Json::make_int(batch_sl)},
                {"active", moengine::Json::make_int(active_sl)},
                {"queue_depth", moengine::Json::make_int(q_depth)},
            })},
            {"tok_s", cur_dec_tps > 0.0 ? moengine::Json::make_float(cur_dec_tps) : moengine::Json::make_null()},
            {"prefill_tok_s_mean", moengine::Json::make_float(cur_pre_tps)},
        })},
        {"speed", moengine::Json::make_object({
            {"decode_tok_s", moengine::Json::make_float(cur_dec_tps)},
            {"prefill_tok_s", moengine::Json::make_float(cur_pre_tps)},
        })},
        {"history", moengine::Json::make_object({
            {"tok_s", dec_hist},
            {"decode", std::move(dec_hist)},
            {"prefill_tok_s_mean", pre_hist},
            {"prefill", std::move(pre_hist)},
        })},
        {"conversation", moengine::Json::make_object({
            {"parked", moengine::Json::make_int(einf.conv_parked)},
            {"bytes", moengine::Json::make_int(conv_bytes)},
            {"evictions", moengine::Json::make_int(einf.conv_evictions)},
        })},
        {"requests", std::move(reqs_arr)},
        {"best", std::move(best_obj)},
        {"hardware", std::move(hw_obj)},
        {"hardware_static", moengine::Json::make_object({
            {"gpus", std::move(gpus_static_arr)},
        })},
        {"totals", moengine::Json::make_object({
            {"since", moengine::Json::make_int(started_at_)},
            {"requests", moengine::Json::make_int(tot_reqs)},
            {"prompt_tokens", moengine::Json::make_int(tot_prompt)},
            {"cached_tokens", moengine::Json::make_int(tot_cached)},
            {"completion_tokens", moengine::Json::make_int(tot_comp)},
            {"prompt", moengine::Json::make_int(tot_prompt)},
            {"reused", moengine::Json::make_int(tot_cached)},
            {"written", moengine::Json::make_int(tot_comp)},
            {"prompt_ms", moengine::Json::make_float(tot_p_ms)},
            {"decode_ms", moengine::Json::make_float(tot_d_ms)},
        })},
        {"pricing", moengine::Json::make_object({
            {"in", moengine::Json::make_float(p.in_per_m)},
            {"out", moengine::Json::make_float(p.out_per_m)},
            {"cache_write", moengine::Json::make_float(p.cache_write_per_m)},
            {"cache_hit", moengine::Json::make_float(p.cache_hit_per_m)},
        })},
        {"monitor_records", moengine::Json::make_int(static_cast<int64_t>(mon_copy.size()))},
    });
}

void HttpServer::handle_status(int fd, const HttpRequest&, const std::string& cors) {
    send_json(fd, 200, "OK", dump_json(build_status_json()), cors);
}

void HttpServer::handle_static_asset(int fd, const HttpRequest&, const std::string& cors, const std::string& rel_path) {
    if (cfg_.web_dir.empty()) {
        send_error(fd, 404, "Not Found", "not_found_error", "WebUI assets not configured (--web-dir)", cors);
        return;
    }
    if (rel_path.empty() || rel_path.find("..") != std::string::npos || rel_path[0] == '/') {
        send_error(fd, 403, "Forbidden", "forbidden", "invalid static asset path", cors);
        return;
    }
    std::error_code ec;
    const std::filesystem::path base = std::filesystem::weakly_canonical(cfg_.web_dir, ec);
    if (ec) {
        send_error(fd, 403, "Forbidden", "forbidden", "invalid web directory", cors);
        return;
    }
    const std::filesystem::path tgt = std::filesystem::weakly_canonical(base / rel_path, ec);
    const std::string base_s = base.string();
    const std::string tgt_s = tgt.string();
    if (ec || tgt_s.rfind(base_s, 0) != 0 || (tgt_s.size() > base_s.size() && tgt_s[base_s.size()] != '/')) {
        send_error(fd, 403, "Forbidden", "forbidden", "static asset escapes web directory", cors);
        return;
    }
    if (!std::filesystem::is_regular_file(tgt, ec)) {
        send_error(fd, 404, "Not Found", "not_found_error", "asset not found: " + rel_path, cors);
        return;
    }
    constexpr uintmax_t kMaxStaticAssetBytes = 16ull << 20;  // 16 MiB
    const uintmax_t fsz = std::filesystem::file_size(tgt, ec);
    if (ec || fsz > kMaxStaticAssetBytes) {
        send_error(fd, 413, "Payload Too Large", "invalid_request_error", "static asset exceeds size limit", cors);
        return;
    }
    std::ifstream ifs(tgt, std::ios::binary);
    if (!ifs) {
        send_error(fd, 404, "Not Found", "not_found_error", "cannot read asset", cors);
        return;
    }
    std::string body;
    body.reserve(static_cast<size_t>(std::min<uintmax_t>(fsz, kMaxStaticAssetBytes)));
    char chunk[16384];
    while (ifs) {
        ifs.read(chunk, sizeof(chunk));
        const std::streamsize got = ifs.gcount();
        if (got <= 0) break;
        if (body.size() + static_cast<size_t>(got) > kMaxStaticAssetBytes) {
            send_error(fd, 413, "Payload Too Large", "invalid_request_error", "static asset exceeds size limit", cors);
            return;
        }
        body.append(chunk, static_cast<size_t>(got));
    }
    const std::string ext = to_lower(tgt.extension().string());
    std::string ct = "application/octet-stream";
    if (ext == ".html") ct = "text/html; charset=utf-8";
    else if (ext == ".css") ct = "text/css; charset=utf-8";
    else if (ext == ".js" || ext == ".mjs") ct = "application/javascript; charset=utf-8";
    else if (ext == ".svg") ct = "image/svg+xml";
    else if (ext == ".png") ct = "image/png";
    else if (ext == ".woff2") ct = "font/woff2";
    else if (ext == ".txt") ct = "text/plain; charset=utf-8";
    send_text(fd, 200, "OK", ct, body, cors);
}

void HttpServer::handle_logs_get(int fd, const HttpRequest& req, const std::string& cors) {
    uint64_t after = 0;
    size_t limit = 200;
    std::string client_instance;
    std::string qval;
    if (query_param(req.target, "after", qval) && !qval.empty() && qval[0] != '-') {
        char* ep = nullptr;
        errno = 0;
        const unsigned long long v = std::strtoull(qval.c_str(), &ep, 10);
        if (errno == 0 && ep && *ep == '\0') after = v;
    }
    if (query_param(req.target, "limit", qval)) limit = std::clamp<size_t>(std::strtoull(qval.c_str(), nullptr, 10), 1, 512);
    if (query_param(req.target, "instance", qval)) client_instance = qval;

    const bool reset = !client_instance.empty() && client_instance != instance_id_;
    if (reset) after = 0;
    moengine::Json lines = moengine::Json::make_array();
    uint64_t latest = after;
    {
        std::lock_guard<std::mutex> lk(log_mu_);
        for (const auto& e : log_ring_) {
            if (e.id > after) {
                lines.items.push_back(moengine::Json::make_object({
                    {"id", moengine::Json::make_int(static_cast<int64_t>(e.id))},
                    {"t", moengine::Json::make_float(e.ts)},
                    {"src", moengine::Json::make_string(e.src)},
                    {"lvl", moengine::Json::make_string(e.lvl)},
                    {"msg", moengine::Json::make_string(e.line)},
                    {"line", moengine::Json::make_string(e.line)},
                }));
                latest = e.id;
                if (lines.items.size() >= limit) break;
            }
        }
    }
    send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({
        {"instance_id", moengine::Json::make_string(instance_id_)},
        {"lines", std::move(lines)},
        {"latest", moengine::Json::make_int(static_cast<int64_t>(latest))},
        {"next", moengine::Json::make_int(static_cast<int64_t>(latest))},
        {"reset", moengine::Json::make_bool(reset)},
    })), cors);
}

void HttpServer::handle_logs_stream(int fd, const HttpRequest& req, const std::string& cors) {
    uint64_t cursor = 0;
    std::string client_instance;
    std::string qval;
    if (query_param(req.target, "after", qval) && !qval.empty() && qval[0] != '-') {
        char* ep = nullptr;
        errno = 0;
        const unsigned long long v = std::strtoull(qval.c_str(), &ep, 10);
        if (errno == 0 && ep && *ep == '\0') cursor = v;
    }
    if (query_param(req.target, "instance", qval)) client_instance = qval;

    bool pending_reset = !client_instance.empty() && client_instance != instance_id_;
    if (pending_reset) cursor = 0;

    if (!send_sse_headers(fd, cors)) return;
    auto dead = std::make_shared<std::atomic<bool>>(false);
    watch_disconnect(fd, [this, dead] {
        dead->store(true);
        log_cv_.notify_all();
    });
    struct Guard {
        HttpServer* srv;
        int fd;
        ~Guard() { srv->unwatch_disconnect(fd); }
    } g{this, fd};

    bool initial = true;
    while (running_.load() && !dead->load()) {
        std::vector<LogEntry> batch;
        {
            std::unique_lock<std::mutex> lk(log_mu_);
            if (!initial) {
                log_cv_.wait_for(lk, std::chrono::milliseconds(500), [&] {
                    return !running_.load() || dead->load() || (!log_ring_.empty() && log_ring_.back().id > cursor);
                });
            }
            for (const auto& e : log_ring_) {
                if (e.id > cursor) batch.push_back(e);
            }
        }
        if (!running_.load() || dead->load()) break;
        if (!initial && batch.empty()) {
            const std::string ping = ": keepalive\n\n";
            if (!moengine::platform::tcp_write_all(fd, ping.data(), ping.size())) break;
            continue;
        }
        moengine::Json arr = moengine::Json::make_array();
        for (const auto& e : batch) {
            cursor = e.id;
            arr.items.push_back(moengine::Json::make_object({
                {"id", moengine::Json::make_int(static_cast<int64_t>(e.id))},
                {"t", moengine::Json::make_float(e.ts)},
                {"src", moengine::Json::make_string(e.src)},
                {"lvl", moengine::Json::make_string(e.lvl)},
                {"msg", moengine::Json::make_string(e.line)},
                {"line", moengine::Json::make_string(e.line)},
            }));
        }
        const bool send_reset = pending_reset;
        pending_reset = false;
        initial = false;
        if (!send_sse_event(fd, "logs", dump_json(moengine::Json::make_object({
                {"instance_id", moengine::Json::make_string(instance_id_)},
                {"lines", std::move(arr)},
                {"next", moengine::Json::make_int(static_cast<int64_t>(cursor))},
                {"reset", moengine::Json::make_bool(send_reset)},
            })))) {
            break;
        }
    }
}

void HttpServer::handle_state_stream(int fd, const HttpRequest&, const std::string& cors) {
    if (!send_sse_headers(fd, cors)) return;
    auto dead = std::make_shared<std::atomic<bool>>(false);
    watch_disconnect(fd, [dead] { dead->store(true); });
    struct Guard {
        HttpServer* srv;
        int fd;
        ~Guard() { srv->unwatch_disconnect(fd); }
    } g{this, fd};

    while (running_.load() && !dead->load()) {
        if (!send_sse_event(fd, "state", dump_json(build_status_json()))) break;
        for (int i = 0; i < 10 && running_.load() && !dead->load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}

void HttpServer::handle_slots_tail(int fd, const HttpRequest& req, const std::string& cors) {
    if (!dashboard_inspection_allowed(req)) {
        send_error(fd, 403, "Forbidden", "forbidden",
                   "Content inspection disabled on non-loopback connections (pass --dashboard-insecure to enable)", cors);
        return;
    }
    std::string id_param;
    if (query_param(req.target, "id", id_param)) {
        // Single-slot tail lookup for WebUI Slot inspect modal (`GET /api/slots/tail?id=0`).
        char* endp = nullptr;
        errno = 0;
        const long slot_idx = std::strtol(id_param.c_str(), &endp, 10);
        if (errno != ERANGE && endp && *endp == '\0' && !id_param.empty() && slot_idx >= 0 &&
            slot_idx <= std::numeric_limits<int>::max()) {
            for (const auto& s : active_engine_ref().slot_snapshots()) {
                if (s.id == static_cast<int>(slot_idx)) {
                    const std::string st = s.admitting ? "prefill" : (s.active ? "decoding" : "idle");
                    send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({
                        {"id", moengine::Json::make_int(s.id)},
                        {"tail", moengine::Json::make_string(s.tail)},
                        {"state", moengine::Json::make_string(st)},
                        {"phase", moengine::Json::make_string(s.admitting ? "prefill" : "decode")},
                        {"generated", moengine::Json::make_int(s.generated)},
                    })), cors);
                    return;
                }
            }
        }
        std::string tail;
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            if (auto it = slot_tails_.find(id_param); it != slot_tails_.end()) tail = it->second;
        }
        send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({
            {"id", moengine::Json::make_string(id_param)},
            {"tail", moengine::Json::make_string(tail)},
            {"state", moengine::Json::make_string("idle")},
            {"phase", moengine::Json::make_string("decode")},
            {"generated", moengine::Json::make_int(0)},
        })), cors);
        return;
    }

    moengine::Json arr = moengine::Json::make_array();
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        for (const auto& [id, tail] : slot_tails_) {
            arr.items.push_back(moengine::Json::make_object({
                {"id", moengine::Json::make_string(id)},
                {"tail", moengine::Json::make_string(tail)},
            }));
        }
    }
    send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({{"slots", std::move(arr)}})), cors);
}

void HttpServer::handle_metrics(int fd, const HttpRequest&, const std::string& cors) {
    EngineClient& eng = active_engine_ref();
    const int up = (eng.ready() && eng.alive()) ? 1 : 0;
    const AdmissionStats ast = eng.admission_stats();
    const EngineInfo einf = eng.info_snapshot();
    std::ostringstream ss;
    ss << "# HELP moengine_up Whether the supervised MoEngine backend is ready (1=ready, 0=down).\n"
       << "# TYPE moengine_up gauge\n"
       << "moengine_up " << up << "\n"
       << "# HELP moengine_requests_total Total completed inference requests.\n"
       << "# TYPE moengine_requests_total counter\n"
       << "moengine_requests_total " << total_requests_.load() << "\n"
       << "# HELP moengine_prompt_tokens_total Total prompt tokens processed.\n"
       << "# TYPE moengine_prompt_tokens_total counter\n"
       << "moengine_prompt_tokens_total " << total_prompt_tokens_.load() << "\n"
       << "# HELP moengine_completion_tokens_total Total completion tokens generated.\n"
       << "# TYPE moengine_completion_tokens_total counter\n"
       << "moengine_completion_tokens_total " << total_completion_tokens_.load() << "\n"
       << "# HELP moengine_slots_total Total configured batch slots.\n"
       << "# TYPE moengine_slots_total gauge\n"
       << "moengine_slots_total " << eng.batch_slots() << "\n"
       << "# HELP moengine_slots_active Currently active batch slots.\n"
       << "# TYPE moengine_slots_active gauge\n"
       << "moengine_slots_active " << eng.active_slots() << "\n"
       << "# HELP moengine_queue_depth Requests currently queued for admission.\n"
       << "# TYPE moengine_queue_depth gauge\n"
       << "moengine_queue_depth " << eng.queue_depth() << "\n"
       << "# HELP moengine_context_tokens Model context window in tokens.\n"
       << "# TYPE moengine_context_tokens gauge\n"
       << "moengine_context_tokens " << einf.context << "\n"
       << "# HELP moengine_parked_models Models currently parked asleep in host RAM.\n"
       << "# TYPE moengine_parked_models gauge\n"
       << "moengine_parked_models " << router_->parked_count() << "\n"
       << "# HELP moengine_arbitrator_evictions_total Total parked models evicted by the GDSF memory arbitrator.\n"
       << "# TYPE moengine_arbitrator_evictions_total counter\n"
       << "moengine_arbitrator_evictions_total " << router_->arbitrator_evictions() << "\n"
       << "# HELP moengine_admission_queue_depth Total requests queued in the FCFS admission and BWAIT queues.\n"
       << "# TYPE moengine_admission_queue_depth gauge\n"
       << "moengine_admission_queue_depth " << ast.queue_depth << "\n"
       << "# HELP moengine_admission_backfills_total Total short requests backfilled ahead of a queued head-of-line BWAIT waiter.\n"
       << "# TYPE moengine_admission_backfills_total counter\n"
       << "moengine_admission_backfills_total " << ast.backfills_total << "\n"
       << "# HELP moengine_admission_drain_mode Whether the BWAIT queue is currently in strict drain mode (1=drain, 0=open).\n"
       << "# TYPE moengine_admission_drain_mode gauge\n"
       << "moengine_admission_drain_mode " << (ast.drain_mode ? 1 : 0) << "\n"
       << "# HELP moengine_ram_ledger_usable_bytes Unified --ram-utilization usable host RAM budget in bytes.\n"
       << "# TYPE moengine_ram_ledger_usable_bytes gauge\n"
       << "moengine_ram_ledger_usable_bytes " << (std::max<int64_t>(0, einf.ram_ledger_usable_mib) << 20) << "\n"
       << "# HELP moengine_ram_ledger_host_kv_used_bytes Active off-resident host KV bytes backed under the unified RAM ledger.\n"
       << "# TYPE moengine_ram_ledger_host_kv_used_bytes gauge\n"
       << "moengine_ram_ledger_host_kv_used_bytes " << (std::max<int64_t>(0, einf.host_kv_used_mib) << 20) << "\n"
       << "# HELP moengine_ram_ledger_host_kv_budget_bytes Unified elastic host KV pool ceiling in bytes.\n"
       << "# TYPE moengine_ram_ledger_host_kv_budget_bytes gauge\n"
       << "moengine_ram_ledger_host_kv_budget_bytes " << (std::max<int64_t>(0, einf.host_kv_budget_mib) << 20) << "\n"
       << "# HELP moengine_ram_ledger_swap_preempt_bytes Host RAM bytes held by VRAM-only swap preemption buffers.\n"
       << "# TYPE moengine_ram_ledger_swap_preempt_bytes gauge\n"
       << "moengine_ram_ledger_swap_preempt_bytes " << (std::max<int64_t>(0, einf.swap_preempt_mib) << 20) << "\n";
    send_text(fd, 200, "OK", "text/plain; version=0.0.4; charset=utf-8", ss.str(), cors);
}

void HttpServer::handle_pricing(int fd, const HttpRequest& req, const std::string& cors) {
    moengine::Json body;
    std::string jerr;
    if (!moengine::parse_json(req.body, body, jerr) || !body.is_object()) {
        send_error(fd, 400, "Bad Request", "invalid_request_error", "body must be a JSON object", cors);
        return;
    }
    PricingConfig next;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        next = pricing_;
    }
    auto read_rate = [&](const char* key, double& dst) -> bool {
        if (const moengine::Json* v = body.get(key); v && !v->is_null()) {
            if (!v->is_number() || !std::isfinite(v->as_double()) || v->as_double() < 0.0) return false;
            dst = v->as_double();
        }
        return true;
    };
    if (!read_rate("in", next.in_per_m) || !read_rate("out", next.out_per_m) ||
        !read_rate("cache_write", next.cache_write_per_m) || !read_rate("cache_hit", next.cache_hit_per_m)) {
        send_error(fd, 400, "Bad Request", "invalid_request_error", "pricing fields must be numbers >= 0", cors);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        pricing_ = next;
    }
    send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({
        {"status", moengine::Json::make_string("ok")},
        {"in", moengine::Json::make_float(next.in_per_m)},
        {"out", moengine::Json::make_float(next.out_per_m)},
        {"cache_write", moengine::Json::make_float(next.cache_write_per_m)},
        {"cache_hit", moengine::Json::make_float(next.cache_hit_per_m)},
    })), cors);
}

void HttpServer::handle_totals_reset(int fd, const HttpRequest&, const std::string& cors) {
    total_requests_.store(0);
    total_prompt_tokens_.store(0);
    total_cached_tokens_.store(0);
    total_completion_tokens_.store(0);
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        started_at_ = unix_now_s();
        total_prompt_ms_ = 0.0;
        total_decode_ms_ = 0.0;
        best_decode_ = {};
        best_prefill_ = {};
        model_totals_.clear();
        hist_decode_.assign(kTelemetryHistoryLen, 0.0);
        hist_prefill_.assign(kTelemetryHistoryLen, 0.0);
    }
    push_log("totals reset", "ctrl", "info");
    send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({{"status", moengine::Json::make_string("ok")}})), cors);
}

void HttpServer::handle_monitor_get(int fd, const HttpRequest& req, const std::string& cors) {
    if (!dashboard_inspection_allowed(req)) {
        send_error(fd, 403, "Forbidden", "forbidden",
                   "Content inspection disabled on non-loopback connections (pass --dashboard-insecure to enable)", cors);
        return;
    }
    std::string req_id;
    if (query_param(req.target, "id", req_id) && !req_id.empty()) {
        MonitorRecord hit;
        bool found = false;
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            for (auto it = monitor_ring_.rbegin(); it != monitor_ring_.rend(); ++it) {
                if (it->id == req_id) {
                    hit = *it;
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            send_error(fd, 404, "Not Found", "not_found_error", "monitor record '" + req_id + "' not found", cors);
            return;
        }
        moengine::Json tc_arr = moengine::Json::make_array();
        for (const auto& tc : hit.tool_calls) {
            tc_arr.items.push_back(moengine::Json::make_object({
                {"id", moengine::Json::make_string(tc.id)},
                {"name", moengine::Json::make_string(tc.name)},
                {"arguments", moengine::Json::make_string(tc.arguments)},
            }));
        }
        moengine::Json tools_arr = moengine::Json::make_array();
        for (const auto& tn : hit.tools) {
            tools_arr.items.push_back(moengine::Json::make_string(tn));
        }
        send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({
            {"id", moengine::Json::make_string(hit.id)},
            {"path", moengine::Json::make_string(hit.path)},
            {"endpoint", moengine::Json::make_string(hit.path)},
            {"model", moengine::Json::make_string(hit.model)},
            {"state", moengine::Json::make_string("done")},
            {"created", moengine::Json::make_int(hit.created)},
            {"time", moengine::Json::make_int(hit.created)},
            {"http_status", moengine::Json::make_int(hit.http_status)},
            {"finish", moengine::Json::make_string(hit.finish_reason)},
            {"finish_reason", moengine::Json::make_string(hit.finish_reason)},
            {"prompt_tokens", moengine::Json::make_int(hit.prompt_tokens)},
            {"reused", moengine::Json::make_int(hit.cached_tokens)},
            {"output_tokens", moengine::Json::make_int(hit.completion_tokens)},
            {"prompt_ms", moengine::Json::make_float(hit.prompt_ms)},
            {"decode_ms", moengine::Json::make_float(hit.decode_ms)},
            {"input", moengine::Json::make_string(hit.input)},
            {"reasoning", moengine::Json::make_string(hit.reasoning)},
            {"output", moengine::Json::make_string(hit.output)},
            {"answer", moengine::Json::make_string(hit.output)},
            {"tool_calls", std::move(tc_arr)},
            {"tools", std::move(tools_arr)},
            {"usage", moengine::Json::make_object({
                {"prompt_tokens", moengine::Json::make_int(hit.prompt_tokens)},
                {"cached_tokens", moengine::Json::make_int(hit.cached_tokens)},
                {"completion_tokens", moengine::Json::make_int(hit.completion_tokens)},
            })},
            {"timings", moengine::Json::make_object({
                {"prompt_ms", moengine::Json::make_float(hit.prompt_ms)},
                {"decode_ms", moengine::Json::make_float(hit.decode_ms)},
            })},
        })), cors);
        return;
    }

    moengine::Json arr = moengine::Json::make_array();
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        for (const auto& r : monitor_ring_) {
            arr.items.push_back(moengine::Json::make_object({
                {"id", moengine::Json::make_string(r.id)},
                {"path", moengine::Json::make_string(r.path)},
                {"created", moengine::Json::make_int(r.created)},
                {"prompt_tokens", moengine::Json::make_int(r.prompt_tokens)},
                {"cached_tokens", moengine::Json::make_int(r.cached_tokens)},
                {"completion_tokens", moengine::Json::make_int(r.completion_tokens)},
                {"finish_reason", moengine::Json::make_string(r.finish_reason)},
            }));
        }
    }
    send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({{"records", std::move(arr)}})), cors);
}

void HttpServer::handle_monitor_clear(int fd, const HttpRequest&, const std::string& cors) {
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        monitor_ring_.clear();
    }
    send_json(fd, 200, "OK", dump_json(moengine::Json::make_object({{"status", moengine::Json::make_string("ok")}})), cors);
}

}  // namespace moengine::program::serve_cpp
