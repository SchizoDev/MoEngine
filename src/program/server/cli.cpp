// src/program/server/cli.cpp - native `moengine serve` CLI parser, config v2 loader, and router supervisor loop.
#include "cli.hpp"

#include "config.hpp"
#include "engine_client.hpp"
#include "http_server.hpp"
#include "hub.hpp"
#include "router.hpp"
#include "security.hpp"

#include "moengine/log.hpp"
#include "moengine/platform/file.hpp"
#include "moengine/platform/memory.hpp"
#include "moengine/platform/process.hpp"
#include "moengine/platform/system.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace moengine::program::serve_cpp {

namespace {

std::atomic<bool> g_stop_requested{false};

void on_signal(int) {
    g_stop_requested.store(true);
}

void print_usage() {
    std::printf(
        "usage: moengine serve MODEL [options] [engine args...]\n"
        "       moengine serve --model PATH [options] [engine args...]\n"
        "       moengine serve --config FILE [options]\n\n"
        "Native C++20 OpenAI-compatible HTTP/SSE server over `moengine --serve` (zero Python runtime).\n"
        "Supports exact Jinja2 (minja) + Qwen4 templates, native libcurl Hub downloads, SSRF-safe multimodal + WebP,\n"
        "priority-weighted GDSF memory arbitration, multi-model SLEEP/WAKE RAM parking, continuous batching,\n"
        "reasoning, tool calls, guided decoding, logprobs, Responses API, Prometheus metrics, and WebUI dashboard.\n"
        "Options:\n"
        "  --config FILE             JSON server config file (v2 or v1 migration; multi-model capable)\n"
        "  --model PATH              Model checkpoint directory, file, or Hub URI (required if no --config)\n"
        "  --hub PROVIDER            Default Hub provider for bare owner/repo ids (`hf` or `modelscope`)\n"
        "  --download-dir DIR        Local Hub cache directory for resolving prefetched snapshots\n"
        "  --revision REV            Default Hub revision (default: main)\n"
        "  --web-dir DIR             WebUI static asset directory (default: auto-detected `web/`)\n"
        "  --image-dir DIR           Allowed local directory for file-based image attachments\n"
        "  --dashboard-insecure      Allow remote dashboard content inspection over plain HTTP\n"
        "  --served-model-name NAME  Public model id reported by /v1/models and responses\n"
        "  --host HOST               Bind address (default 127.0.0.1)\n"
        "  --port PORT               Bind port (default 8080)\n"
        "  --api-key KEY             Require Bearer/x-api-key authentication (also MOENGINE_API_KEY)\n"
        "  --api-key-file PATH       Read API key from first line of file\n"
        "  --allowed-host HOST       Additional Host header allowed (repeatable)\n"
        "  --cors-origin ORIGIN      Additional CORS Origin allowed (repeatable)\n"
        "  --max-queued N            Bounded admission queue depth (default 64)\n"
        "  --ram-utilization F       Unified host RAM watermark in (0, 1] for parking & RAM guard\n"
        "  --model-cache-mib N       RAM parking budget in MiB (0 = disable parking)\n"
        "  --engine-bin PATH         Engine binary to spawn (default: this moengine binary)\n"
        "  --engine-log PATH         File path for child engine log\n"
        "  --validate-config         Read-only validation without starting engines, binding ports, or touching GPU\n"
        "  -h, --help                Show this help\n");
}

}  // namespace

int serve_cpp_subcommand(int argc, char** argv) {
    std::string config_file;
    std::string cli_model_path;
    std::string cli_served_name;
    bool has_cli_host = false;
    std::string cli_host = "127.0.0.1";
    bool has_cli_port = false;
    int cli_port = 8080;
    std::string cli_api_key;
    std::string cli_api_key_file;
    std::string cli_engine_bin;
    std::string cli_engine_log;
    std::string cli_hub = "hf";
    bool has_cli_hub = false;
    std::string cli_download_dir;
    std::string cli_revision;
    std::string cli_web_dir;
    std::string cli_image_dir;
    bool cli_dashboard_insecure = false;
    bool has_cli_max_queued = false;
    int cli_max_queued = 64;
    double cli_ram_util = 0.0;
    int64_t cli_model_cache_mib = -1;
    bool validate_only = false;
    std::vector<std::string> cli_allowed_hosts;
    std::vector<std::string> cli_cors_origins;
    std::vector<std::string> extra_engine_args;

    if (const char* env_key = std::getenv("MOENGINE_API_KEY"); env_key && env_key[0] != '\0') {
        cli_api_key = env_key;
    }

    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        std::string uerr;
        if (is_unsupported_vllm_flag(a, uerr)) {
            moengine::log::error("moengine serve", "%s", uerr.c_str());
            return 2;
        }
        auto need_val = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) {
                moengine::log::error("moengine serve", "%s requires a value", a.c_str());
                return false;
            }
            dst = argv[++i];
            return true;
        };
        if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        }
        if (a == "--validate-config") {
            validate_only = true;
        } else if (a == "--config") {
            if (!need_val(config_file)) return 2;
        } else if (a == "--model") {
            if (!need_val(cli_model_path)) return 2;
        } else if (a == "--served-model-name") {
            if (!need_val(cli_served_name)) return 2;
        } else if (a == "--host") {
            if (!need_val(cli_host)) return 2;
            has_cli_host = true;
        } else if (a == "--port") {
            std::string p;
            if (!need_val(p)) return 2;
            char* endp = nullptr;
            const long v = std::strtol(p.c_str(), &endp, 10);
            if (!endp || *endp != '\0' || v < 0 || v > 65535) {
                moengine::log::error("moengine serve", "--port: invalid port '%s'", p.c_str());
                return 2;
            }
            cli_port = static_cast<int>(v);
            has_cli_port = true;
        } else if (a == "--api-key") {
            if (!need_val(cli_api_key)) return 2;
        } else if (a == "--api-key-file") {
            if (!need_val(cli_api_key_file)) return 2;
        } else if (a == "--allowed-host") {
            std::string h;
            if (!need_val(h)) return 2;
            cli_allowed_hosts.push_back(std::move(h));
        } else if (a == "--cors-origin") {
            std::string o;
            if (!need_val(o)) return 2;
            cli_cors_origins.push_back(std::move(o));
        } else if (a == "--max-queued" || a == "--max-queue") {
            std::string q;
            if (!need_val(q)) return 2;
            char* ep = nullptr;
            errno = 0;
            const long long v = std::strtoll(q.c_str(), &ep, 10);
            if (errno == ERANGE || !ep || *ep != '\0' || q.empty() || v < 1 || v > 1000000) {
                moengine::log::error("moengine serve", "--max-queued must be an integer in 1..1000000");
                return 2;
            }
            cli_max_queued = static_cast<int>(v);
            has_cli_max_queued = true;
        } else if (a == "--ram-utilization") {
            std::string r;
            if (!need_val(r)) return 2;
            char* ep = nullptr;
            const double v = std::strtod(r.c_str(), &ep);
            if (!ep || *ep != '\0' || v <= 0.0 || v > 1.0) {
                moengine::log::error("moengine serve", "--ram-utilization must be in (0, 1]");
                return 2;
            }
            cli_ram_util = v;
        } else if (a == "--model-cache-mib") {
            std::string m;
            if (!need_val(m)) return 2;
            char* ep = nullptr;
            const long long v = std::strtoll(m.c_str(), &ep, 10);
            if (!ep || *ep != '\0' || v < 0) {
                moengine::log::error("moengine serve", "--model-cache-mib must be >= 0");
                return 2;
            }
            cli_model_cache_mib = v;
        } else if (a == "--engine-bin") {
            if (!need_val(cli_engine_bin)) return 2;
        } else if (a == "--engine-log") {
            if (!need_val(cli_engine_log)) return 2;
        } else if (a == "--hub") {
            if (!need_val(cli_hub)) return 2;
            has_cli_hub = true;
            if (cli_hub != "hf" && cli_hub != "modelscope") {
                moengine::log::error("moengine serve", "--hub: expected 'hf' or 'modelscope'");
                return 2;
            }
        } else if (a == "--download-dir") {
            if (!need_val(cli_download_dir)) return 2;
        } else if (a == "--revision") {
            if (!need_val(cli_revision)) return 2;
        } else if (a == "--web-dir") {
            if (!need_val(cli_web_dir)) return 2;
        } else if (a == "--image-dir") {
            if (!need_val(cli_image_dir)) return 2;
        } else if (a == "--dashboard-insecure") {
            cli_dashboard_insecure = true;
        } else if (i == 2 && cli_model_path.empty() && config_file.empty() && !a.empty() && a[0] != '-') {
            cli_model_path = a;
        } else {
            extra_engine_args.push_back(a);
        }
    }

    ServeConfig cfg;
    if (!config_file.empty()) {
        std::string cerr;
        if (!load_serve_config_file(config_file, cfg, cerr)) {
            moengine::log::error("moengine serve", "%s", cerr.c_str());
            return 2;
        }
    }

    if (has_cli_host) cfg.host = cli_host;
    if (has_cli_port) cfg.port = cli_port;
    if (!cli_api_key.empty()) cfg.api_key = cli_api_key;
    if (!cli_api_key_file.empty()) cfg.api_key_file = cli_api_key_file;
    if (has_cli_max_queued) cfg.max_queued = cli_max_queued;
    if (cli_ram_util > 0.0) cfg.ram_utilization = cli_ram_util;
    if (cli_model_cache_mib >= 0) cfg.model_cache_mib = cli_model_cache_mib;
    if (!cli_engine_bin.empty()) cfg.engine_bin = cli_engine_bin;
    if (!cli_engine_log.empty()) cfg.engine_log = cli_engine_log;
    if (!cli_web_dir.empty()) cfg.web_dir = cli_web_dir;
    if (!cli_image_dir.empty()) cfg.image_dir = cli_image_dir;
    if (!has_cli_hub && !cfg.hub.empty()) cli_hub = cfg.hub;
    if (!cli_download_dir.empty()) cfg.download_dir = cli_download_dir;
    if (cli_download_dir.empty() && !cfg.download_dir.empty()) cli_download_dir = cfg.download_dir;
    if (cli_revision.empty() && !cfg.revision.empty()) cli_revision = cfg.revision;
    if (cli_dashboard_insecure) cfg.dashboard_insecure = true;
    for (auto& h : cli_allowed_hosts) cfg.allowed_hosts.push_back(std::move(h));
    for (auto& o : cli_cors_origins) cfg.cors_origins.push_back(std::move(o));

    if (cfg.models.empty()) {
        if (cli_model_path.empty()) {
            moengine::log::error("moengine serve", "missing --model PATH or --config FILE (run `moengine serve --help`)");
            return 2;
        }
        ModelEntryConfig m;
        m.model_path = cli_model_path;
        m.served_name = cli_served_name;
        m.max_queued = cfg.max_queued;
        m.engine_args = extra_engine_args;
        cfg.models.push_back(std::move(m));
    } else if (!extra_engine_args.empty()) {
        for (auto& m : cfg.models) {
            for (const auto& ea : extra_engine_args) m.engine_args.push_back(ea);
        }
    }

    if (!cfg.api_key_file.empty()) {
        std::string kerr;
        if (!api_key_from_file(cfg.api_key_file, cfg.api_key, kerr)) {
            moengine::log::error("moengine serve", "%s", kerr.c_str());
            return 2;
        }
    }

    SecurityPolicy sec;
    std::string serr;
    if (!build_security_policy(cfg.host, cfg.api_key, cfg.allowed_hosts, cfg.cors_origins, sec, serr)) {
        moengine::log::error("moengine serve", "%s", serr.c_str());
        return 2;
    }
    if (exposed_without_key(sec.bind_host, sec.api_key)) {
        moengine::log::error(
            "moengine serve",
            "refusing to listen on non-loopback host '%s' without --api-key / --api-key-file / MOENGINE_API_KEY",
            sec.bind_host.c_str());
        return 2;
    }

    const int64_t host_ram_mib = static_cast<int64_t>(moengine::platform::effective_total_memory() >> 20);
    finalize_ram_budgets(cfg, host_ram_mib);

    if (cfg.engine_bin.empty()) {
        cfg.engine_bin = moengine::platform::module_path();
        if (cfg.engine_bin.empty()) {
            moengine::log::error("moengine serve", "cannot determine path to moengine binary");
            return 1;
        }
    }

    // Resolve model references (local path precedence > file:// > hf:// > modelscope:// > bare owner/repo).
    // Strictly read-only: never downloads during --validate-config.
    for (auto& m : cfg.models) {
        ModelReference ref;
        std::string rerr;
        if (!parse_model_reference(m.model_path, cli_hub, cli_revision, ref, rerr)) {
            moengine::log::error("moengine serve", "invalid model reference '%s': %s", m.model_path.c_str(), rerr.c_str());
            return 2;
        }
        if (ref.provider == HubProvider::Local) {
            m.model_path = ref.local_path;
        } else if (!validate_only) {
            std::string resolved;
            if (!resolve_cached_model_path(ref, cfg.download_dir, resolved, rerr)) {
                if (!download_hub_model(ref, cfg.download_dir, resolved, rerr)) {
                    moengine::log::error("moengine serve", "%s", rerr.c_str());
                    return 2;
                }
            }
            m.model_path = resolved;
        }
    }

    if (validate_only) {
        std::printf("serve config valid: version=%d host=%s port=%d models=%zu auth=%s max_queued=%d "
                    "ram_floor_mib=%lld model_cache_mib=%lld\n",
                    cfg.version, sec.bind_host.c_str(), cfg.port, cfg.models.size(),
                    sec.api_key.empty() ? "none" : "api-key", cfg.max_queued,
                    static_cast<long long>(cfg.ram_floor_mib), static_cast<long long>(cfg.model_cache_mib));
        return 0;
    }

    if (cfg.web_dir.empty()) {
        std::error_code ec;
        const auto exe_dir = std::filesystem::path(cfg.engine_bin).parent_path();
        const std::filesystem::path cands[] = {
            exe_dir / "../web",
            std::filesystem::path("web"),
            exe_dir / "../serve/web",
            std::filesystem::path("serve/web"),
        };
        for (const auto& c : cands) {
            if (std::filesystem::is_directory(c, ec)) {
                cfg.web_dir = std::filesystem::weakly_canonical(c, ec).string();
                break;
            }
        }
    }

    if (cfg.engine_log.empty()) {
        // Inherit parent stderr so child engine diagnostics reach systemd/terminal logs with zero unsolicited SSD files.
        cfg.engine_log = "-";
    }

    ModelRouter router(cfg);
    std::string eerr;
    moengine::log::info("moengine serve", "starting default model %s (%zu configured)...",
                        cfg.models[0].model_path.c_str(), cfg.models.size());
    if (!router.start_default(eerr)) {
        moengine::log::error("moengine serve", "engine startup failed: %s", eerr.c_str());
        return 1;
    }
    router.start_ram_guard();

    HttpServerConfig hcfg;
    hcfg.host = sec.bind_host;
    hcfg.port = static_cast<uint16_t>(cfg.port);
    hcfg.web_dir = cfg.web_dir;
    hcfg.image_dir = cfg.image_dir;
    hcfg.dashboard_insecure = cfg.dashboard_insecure;
    hcfg.security = sec;

    HttpServer server(router, std::move(hcfg));
    server.push_log("moengine serve started");
    std::string herr;
    if (!server.start(herr)) {
        moengine::log::error("moengine serve", "HTTP server failed to bind %s:%d: %s",
                             sec.bind_host.c_str(), cfg.port, herr.c_str());
        router.stop_all();
        return 1;
    }

    g_stop_requested.store(false);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    EngineClient* act = router.active_engine();
    char ready_msg[384];
    std::snprintf(ready_msg, sizeof(ready_msg),
                  "listening on http://%s:%u (model=%s, models=%zu, dialect=%s, context=%lld, batch_slots=%d)",
                  sec.bind_host.c_str(), static_cast<unsigned>(server.bound_port()),
                  act ? act->model_name().c_str() : "-", router.model_count(),
                  act ? dialect_name(act->dialect()) : "-",
                  act ? static_cast<long long>(act->info().context) : 0LL,
                  act ? act->batch_slots() : 1);
    moengine::log::info("moengine serve", "%s", ready_msg);
    server.push_log(ready_msg);

    while (!g_stop_requested.load() && router.should_keep_running()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    moengine::log::info("moengine serve", "shutting down...");
    server.stop();
    router.stop_all();
    return g_stop_requested.load() ? 0 : 1;
}

}  // namespace moengine::program::serve_cpp
