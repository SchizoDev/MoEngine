// src/program/server/config.hpp - Config v2 + v1 migration parser and read-only validator (Issue #202 Stage 5).
#pragma once

#include "moengine/json.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace moengine::program::serve_cpp {

struct SteeringAlias {
    std::string alias;
    std::string profile;
    double alpha = 1.0;
};

struct LoraAlias {
    std::string alias;
    std::string adapter;
    double scale = 1.0;
};

struct ModelEntryConfig {
    std::string model_path;
    std::string served_name;
    std::vector<std::string> aliases;
    std::vector<SteeringAlias> steering_aliases;
    std::vector<LoraAlias> lora_aliases;
    std::optional<bool> lossy;
    std::string effect_summary;
    bool composable_tags = true;
    std::string tag_separator = ":";
    bool park = true;
    bool fit_max_tokens = false;
    int64_t park_ram_mib = -1;  // -1 = auto
    double priority = 50.0;     // Priority-Weighted GDSF arbitrator weight
    double decay_tau_s = 3600.0;
    int max_queued = 64;
    std::vector<std::string> engine_args;
    /// Optional explicit command argv (used by tests to run mock line-protocol children).
    std::vector<std::string> override_argv;
};

struct ServeConfig {
    int version = 2;
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string api_key;
    std::string api_key_file;
    std::vector<std::string> allowed_hosts;
    std::vector<std::string> cors_origins;
    std::string engine_bin;
    std::string engine_log;
    std::string web_dir;
    std::string image_dir;
    std::string hub;
    std::string download_dir;
    std::string revision;
    bool dashboard_insecure = false;
    int max_queued = 64;
    bool max_queued_given = false;
    int startup_timeout_ms = 300000;
    int swap_drain_timeout_ms = 10000;  // bounded drain wait before refusing model swap (Issue #16)
    double ram_utilization = 0.0;   // 0 = unset; (0, 1] auto-computes ram_floor_mib + model_cache_mib
    int64_t ram_floor_mib = 0;      // minimum free host RAM floor
    int64_t model_cache_mib = 0;    // RAM parking budget (0 = parking disabled)
    std::vector<ModelEntryConfig> models;
};

/// Returns true and sets `err` if `flag` is one of the unsupported canonical vLLM flags that must fail fast.
bool is_unsupported_vllm_flag(const std::string& flag, std::string& err);

/// Parses a JSON config string (supports v2 and v1 migration) without touching CUDA, network, or disk downloads.
bool parse_serve_config_json(const std::string& json_text, const std::string& base_dir,
                             ServeConfig& out, std::string& err);

/// Reads and parses a `--config FILE` JSON config file (strictly read-only).
bool load_serve_config_file(const std::string& path, ServeConfig& out, std::string& err);

/// Finalizes RAM parking budgets from `--ram-utilization` / `--model-cache-mib` and host RAM (read-only).
void finalize_ram_budgets(ServeConfig& cfg, int64_t total_host_ram_mib);

}  // namespace moengine::program::serve_cpp
