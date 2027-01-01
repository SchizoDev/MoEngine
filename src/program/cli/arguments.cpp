#include "arguments.hpp"
#include "help.hpp"
#include "tokens.hpp"

#include "moengine/core/diag.hpp"
#include "moengine/core/slot_modifiers.hpp"
#include "moengine/json.hpp"
#include "moengine/log.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/model/flags.hpp"
#include "moengine/plugins/registry.hpp"
#include "moengine/program/context.hpp"
#include "moengine/program/ram_budget.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <sstream>

namespace moengine::program::cli {
namespace {
bool parse_i64(const std::string& raw, int64_t& value) {
    if (raw.empty()) return false;
    const auto res = std::from_chars(raw.data(), raw.data() + raw.size(), value);
    return res.ec == std::errc{} && res.ptr == raw.data() + raw.size();
}

bool parse_i32_range(const std::string& raw, int& value, int lo, int hi) {
    int64_t tmp = 0;
    if (!parse_i64(raw, tmp) || tmp < lo || tmp > hi) return false;
    value = static_cast<int>(tmp);
    return true;
}

bool unsupported_vllm_flag(const std::string& a) {
    static constexpr const char* const flags[] = {
        "--tensor-parallel-size", "--tool-call-parser", "--reasoning-parser",
        "--kv-cache-memory-bytes", "--max-num-batched-tokens",
    };
    for (const char* flag : flags) {
        const std::string name(flag);
        if (a == name || a.rfind(name + "=", 0) == 0) return true;
    }
    return false;
}
}  // namespace

std::optional<int> parse_options(int argc, char** argv, CommonOptions& o, const model::ModelAdapter* adapter) {
    bool have_tokens = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        bool missing_val = false;
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                moengine::log::error("moengine", "%s needs a value", what);
                missing_val = true;
                return "";
            }
            return argv[++i];
        };
        if (unsupported_vllm_flag(a)) {
            moengine::log::error("moengine", "%s is not supported; this canonical vLLM option is not implemented", a.c_str());
            return 2;
        }
        bool parsed = true;
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--model") o.model = next("--model");
        else if (a.rfind("--model=", 0) == 0) o.model = a.substr(8);
        else if (a == "--tokens") {
            if (have_tokens) { moengine::log::error("moengine", "supply one token input only"); return 2; }
            std::string e;
            if (!parse_i64_list(next("--tokens"), o.tokens, e)) { moengine::log::error("moengine", "%s", e.c_str()); return 2; }
            have_tokens = true;
        }
        else if (a == "--tokens-file") {
            if (have_tokens) { moengine::log::error("moengine", "supply one token input only"); return 2; }
            if (const auto code = load_tokens_file(next("--tokens-file"), o.tokens)) return *code;
            have_tokens = true;
        }
        else if (a == "--max-new") {
            const std::string raw = next("--max-new");
            if (missing_val) return 2;
            int64_t v = 0;
            if (!parse_i64(raw, v) || v < 0) {
                moengine::log::error("moengine", "--max-new needs a nonnegative integer");
                return 2;
            }
            o.max_new = v;
        }
        else if (a == "--max-model-len" || a == "--max-context") {
            const std::string raw = next(a.c_str());
            int64_t context = 0;
            std::string error;
            if (!moengine::program::parse_max_context_value(raw, context, error)) {
                moengine::log::error("moengine", "%s: %s", a.c_str(), error.c_str());
                return 2;
            }
            o.max_context = context;
            o.max_context_given = true;
            o.max_context_resolved = false;
        }
        else if (a == "--diag-dump") o.diag_dump = next("--diag-dump");
        // a Hugging Face checkpoint directory served without a pack: what the direct loader stores the weights as
        else if (a == "--dflash2-dir") o.dflash2_dir = next("--dflash2-dir");
        else if (a == "--lora") {
            o.lora_path = next("--lora");
            if (!missing_val) o.lossy.push_back({"--lora " + o.lora_path, "runtime LoRA adapter overlay: " + o.lora_path});
        }
        else if (a == "--lora-scale") {
            const char* raw = next("--lora-scale");
            char* end = nullptr;
            const float v = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(v)) {
                moengine::log::error("moengine", "--lora-scale needs a finite float");
                return 2;
            }
            o.lora_scale = v;
        }
        else if (a == "--diag-tier-ram") {
            const std::string raw = next("--diag-tier-ram");
            if (missing_val || !parse_i32_range(raw, o.diag_tier_ram, -1, INT32_MAX)) {
                moengine::log::error("moengine", "--diag-tier-ram needs an integer >= -1");
                return 2;
            }
        }
        else if (a == "--diag-tier-vram") {
            const std::string raw = next("--diag-tier-vram");
            if (missing_val || !parse_i32_range(raw, o.diag_tier_vram, -1, INT32_MAX)) {
                moengine::log::error("moengine", "--diag-tier-vram needs an integer >= -1");
                return 2;
            }
        }
        else if (a == "--diag-tier-frozen") o.diag_tier_frozen = true;
        else if (a == "--diag-serial-prompt") o.diag_serial_prompt = true;
        else if (a == "--diag-logits") o.diag_logits = next("--diag-logits");
        else if (a == "--diag-batch-check") o.diag_batch_check = true;
        else if (a == "--diag-gpu-check") o.diag_gpu_check = true;
        else if (a == "--diag-gpu-same") o.diag_gpu_same = true;
        else if (a == "--diag-gpu-trace") o.diag_gpu_trace = next("--diag-gpu-trace");
        else if (a == "--diag-gpu-ref") o.diag_gpu_ref = next("--diag-gpu-ref");
        else if (a == "--image") o.images.push_back(next("--image"));
        else if (a == "--image-at") {
            const std::string raw = next("--image-at");
            int64_t v = 0;
            if (missing_val || !parse_i64(raw, v) || v < 0) {
                moengine::log::error("moengine", "--image-at needs a nonnegative integer");
                return 2;
            }
            o.image_at.push_back(v);
        }
        else if (a == "--image-pad-id") {
            const std::string raw = next("--image-pad-id");
            int64_t v = 0;
            if (missing_val || !parse_i64(raw, v) || v < 0) {
                moengine::log::error("moengine", "--image-pad-id needs a nonnegative integer");
                return 2;
            }
            o.image_pad_id = v;
            o.image_pad_given = true;
        }
        else if (a == "--greedy") o.greedy = true;
        else if (a == "--no-greedy") o.greedy = false;
        else if (a == "--seed") {
            const std::string value = next("--seed");
            uint64_t s = 0;
            const auto res = std::from_chars(value.data(), value.data() + value.size(), s);
            if (res.ec != std::errc{} || res.ptr != value.data() + value.size()) {
                moengine::log::error("moengine", "--seed needs an unsigned 64-bit integer");
                return 2;
            }
            o.seed = s;
            if (o.temperature > 0.0f) o.greedy = false;
        }
        else if (a == "--top-k") {
            const std::string raw = next("--top-k");
            if (missing_val || !parse_i32_range(raw, o.top_k, -1, INT32_MAX)) {
                moengine::log::error("moengine", "--top-k needs an integer >= -1");
                return 2;
            }
        }
        else if (a == "--top-p") {
            const char* raw = next("--top-p");
            char* end = nullptr;
            const float v = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(v) || !(v > 0.0f && v <= 1.0f)) {
                moengine::log::error("moengine", "--top-p needs a finite number in (0, 1]");
                return 2;
            }
            o.top_p = v;
        }
        else if (a == "--temperature") {
            const char* raw = next("--temperature");
            char* end = nullptr;
            const float v = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(v) || v < 0.0f) {
                moengine::log::error("moengine", "--temperature needs a finite number >= 0");
                return 2;
            }
            o.temperature = v;
            if (v == 0.0f) o.greedy = true;
        }
        else if (a == "--pool-workers") {
            const std::string raw = next("--pool-workers");
            if (missing_val || !parse_i32_range(raw, o.pool_workers, 0, INT32_MAX)) {
                moengine::log::error("moengine", "--pool-workers needs a nonnegative integer");
                return 2;
            }
            o.pool_workers_given = true;
        }
        else if (a == "--pool-affinity") {
            const std::string v = next("--pool-affinity");
            o.pool_affinity_given = true;
            if (v == "auto") o.pool_affinity = moengine::kernels::cpu::PoolAffinity::Auto;
            else if (v == "p-cores" || v == "pcores") o.pool_affinity = moengine::kernels::cpu::PoolAffinity::PCores;
            else if (v == "all") o.pool_affinity = moengine::kernels::cpu::PoolAffinity::All;
            else {
                moengine::log::error("moengine generate", "unknown --pool-affinity value '%s' (expected auto, p-cores, or all)", v.c_str());
                return 2;
            }
        }
        else parsed = false;
        // The chain continues in a second statement: the compiler limits how deeply `else if` blocks may nest.
        if (!parsed) {
        if (a == "--expert-cache") {
            const std::string v = next("--expert-cache");
            if (missing_val) return 2;
            if (v == "auto") {
                o.expert_cache = -1;
            } else if (!parse_i32_range(v, o.expert_cache, -1, INT32_MAX)) {
                moengine::log::error("moengine", "--expert-cache needs 'auto' or an integer >= -1");
                return 2;
            }
        }
        else if (a == "--gpu") o.gpu = next("--gpu");
        else if (a == "--gpu-mode") o.gpu_mode = next("--gpu-mode");
        else if (a == "--gpu-share") o.gpu_share = next("--gpu-share");
        else if (a == "--gpu-plan") o.gpu_plan = true;
        else if (a == "--diag-gpu-cut") {
            const std::string raw = next("--diag-gpu-cut");
            if (missing_val || !parse_i32_range(raw, o.diag_gpu_cut, -1, INT32_MAX)) {
                moengine::log::error("moengine", "--diag-gpu-cut needs an integer >= -1");
                return 2;
            }
        }
        else if (a == "--ppl-base") o.ppl_base = next("--ppl-base");
        else if (a == "--ppl-out") o.ppl_out = next("--ppl-out");
        else if (a == "--vram-reserve-mib") {
            const std::string raw = next("--vram-reserve-mib");
            if (missing_val || !parse_i32_range(raw, o.vram_reserve_mib, 0, INT32_MAX)) {
                moengine::log::error("moengine", "--vram-reserve-mib needs a nonnegative integer");
                return 2;
            }
            o.vram_reserve_given = true;
        }
        else if (a == "--max-num-seqs" || a == "--max-running") {
            const std::string raw = next(a.c_str());
            int64_t count = 0;
            if (!parse_i64(raw, count) || count < 0 || count > INT32_MAX) {
                moengine::log::error("moengine", "%s needs a nonnegative integer within range", a.c_str());
                return 2;
            }
            o.max_running = (int) count;
            o.max_running_given = true;
        }
        else if (a == "--enable-prefix-caching") { if (o.prompt_cache <= 0) o.prompt_cache = 6; }
        else if (a == "--disable-prefix-caching" || a == "--no-enable-prefix-caching") { o.prompt_cache = 0; }
        else if (a == "--kv-cache-dtype") { o.kv = next("--kv-cache-dtype"); }
        else if (a == "--plugin") { o.plugins.push_back(next("--plugin")); }
        else if (a.rfind("--plugin=", 0) == 0) { o.plugins.push_back(a.substr(9)); }
        else if (a == "--transform") { o.transforms.push_back(next("--transform")); }
        else if (a.rfind("--transform=", 0) == 0) { o.transforms.push_back(a.substr(12)); }
        else if (a == "--transform-config") { o.transform_config = next("--transform-config"); }
        else if (a.rfind("--transform-config=", 0) == 0) { o.transform_config = a.substr(19); }
        else if (a == "--grammar") {
            const std::string v = next("--grammar");
            if (v != "on" && v != "off") { moengine::log::error("moengine", "--grammar: on or off"); return 2; }
            o.grammar = v == "on";
        }
        else if (a == "--more-samplers") {
            const std::string v = next("--more-samplers");
            if (v != "on" && v != "off") { moengine::log::error("moengine", "--more-samplers: on or off"); return 2; }
            o.more_samplers = v == "on";
        }
        else if (a == "--kv-pool") {
            const std::string v = next("--kv-pool");
            if (v != "on" && v != "off") { moengine::log::error("moengine", "--kv-pool: on or off"); return 2; }
            o.kv_pool = v == "on";
        }
        else if (a == "--gap-warnings" || a.rfind("--gap-warnings=", 0) == 0) {
            moengine::core::Diag& d = moengine::core::diagnostics();
            d.gap_warnings = true;
            const bool eq = a.size() > 14 && a[14] == '=';   // the value after the =
            std::string v = eq ? a.substr(15) : std::string();
            if (!eq && i + 1 < argc) {   // the server splits --flag=VALUE into two words: consume the next only when it is a value
                const std::string nx = argv[i + 1];
                char* e = nullptr;
                std::strtod(nx.c_str(), &e);   // whatever its value: a number is this flag's word, judged below
                if (nx == "all" || (e != nx.c_str() && *e == '\0')) { v = nx; ++i; }
            }
            if (eq && v.empty()) { moengine::log::error("moengine", "--gap-warnings: N > 0 or all"); return 2; }
            if (!v.empty()) {   // all: no per-slot limit; N: the bar in ms, a finite number > 0
                if (v == "all") d.gap_warnings_all = true;
                else {
                    char* end = nullptr;
                    const double bar = std::strtod(v.c_str(), &end);
                    if (!(end != v.c_str() && *end == '\0' && std::isfinite(bar) && bar > 0.0)) {
                        moengine::log::error("moengine", "--gap-warnings: N > 0 or all");
                        return 2;
                    }
                    d.gap_warnings_bar_ms = bar;
                }
            }
        }
        else if (a == "--trace-ring" || a.rfind("--trace-ring=", 0) == 0) {
            const bool eq = a.size() > 12 && a[12] == '=';   // the value after the =
            std::string v = eq ? a.substr(13) : std::string("10");   // bare --trace-ring: 10 s of history
            if (!eq && i + 1 < argc) {   // the server splits --flag=VALUE into two words: consume the next only when it is a number
                const std::string nx = argv[i + 1];
                char* e = nullptr;
                std::strtod(nx.c_str(), &e);   // a number is this flag's word, judged below
                if (e != nx.c_str() && *e == '\0') { v = nx; ++i; }
            }
            char* end = nullptr;
            const double s = std::strtod(v.c_str(), &end);   // --trace-ring= with nothing after the = fails here
            if (!(end != v.c_str() && *end == '\0' && std::isfinite(s) && s > 0.0 && s <= 60.0)) {
                moengine::log::error("moengine", "--trace-ring: SECONDS in (0, 60]");
                return 2;
            }
            moengine::core::diagnostics().trace_ring_s = s;
        }
        else if (a == "--trace-gap-ms" || a.rfind("--trace-gap-ms=", 0) == 0) {
            const bool eq = a.size() > 14 && a[14] == '=';   // the value after the =
            std::string v;   // a value is required: --trace-gap-ms=MS or --trace-gap-ms MS
            if (eq) v = a.substr(15);
            else if (i + 1 < argc) { v = argv[i + 1]; ++i; }
            char* end = nullptr;
            const double ms = std::strtod(v.c_str(), &end);   // --trace-gap-ms with no value fails here
            if (!(end != v.c_str() && *end == '\0' && std::isfinite(ms) && ms > 0.0)) {
                moengine::log::error("moengine", "--trace-gap-ms: MS is a finite number > 0");
                return 2;
            }
            moengine::core::diagnostics().trace_gap_ms = ms;
        }
        else if (a == "--trace-dir") moengine::core::diagnostics().trace_dir = next("--trace-dir");
        else if (a == "--stop-eos") o.stop_eos = true;
        else if (a == "--serve") o.serve = true;
        else if (a == "--vision") { o.vision = true; o.vision_in_engine = true; }
        else if (a == "--vision-ssd") { o.vision = true; o.vision_in_engine = true; o.vision_ssd = true; }
        else if (a == "--vision-idle-s") {
            const std::string raw = next("--vision-idle-s");
            if (missing_val || !parse_i32_range(raw, o.vision_idle_s, 0, INT32_MAX)) {
                moengine::log::error("moengine", "--vision-idle-s needs a nonnegative integer");
                return 2;
            }
        }
        else if (a == "--vision-dir") o.vision_dir = next("--vision-dir");
        else if (a == "--vision-external") o.vision = true;
        else if (a == "--prompt-cache") {
            const std::string raw = next("--prompt-cache");
            if (missing_val || !parse_i32_range(raw, o.prompt_cache, 0, INT32_MAX)) {
                moengine::log::error("moengine", "--prompt-cache needs a nonnegative integer");
                return 2;
            }
        }
        else if (a == "--kv-offloading-backend") {
            const std::string backend = next("--kv-offloading-backend");
            std::string lower = backend;
            for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (lower == "native" || lower == "lmcache") {
                moengine::log::error("moengine",
                                     "--kv-offloading-backend %s requests vLLM CPU KV offload, which is not implemented; "
                                     "use --conversation-cache-mib for parked conversation RAM or "
                                     "--conversation-cache-disk-mib + --conversation-cache-dir for explicit disk caching",
                                     backend.c_str());
                return 2;
            }
            moengine::log::error("moengine",
                                 "--kv-offloading-backend %s is no longer an alias for MoEngine's disk conversation cache "
                                 "(vLLM uses --kv-offloading-backend for CPU offload backends such as 'native'); "
                                 "migrate to --conversation-cache-dir %s with --conversation-cache-disk-mib <MiB>",
                                 backend.c_str(), backend.c_str());
            return 2;
        }
        else if (a == "--kv-offloading-size") {
            (void) next("--kv-offloading-size");
            moengine::log::error("moengine",
                                 "--kv-offloading-size is vLLM's CPU KV offload size in GiB (not implemented) and is no "
                                 "longer an alias for MoEngine's MiB disk cache; migrate to --conversation-cache-disk-mib "
                                 "<MiB> with --conversation-cache-dir <DIR>, or use --conversation-cache-mib <MiB> for "
                                 "parked conversation RAM");
            return 2;
        }
        else if (a == "--conversation-cache-dir") o.conversation_cache_dir = next(a.c_str());
        else if (a == "--conversation-cache-tmpfs-dir")
            o.conversation_cache_tmpfs_dir = next("--conversation-cache-tmpfs-dir");
        else if (a == "--conversation-cache-mib" || a == "--conversation-cache-slots" ||
                 a == "--conversation-cache-min-free-mib" ||
                 a == "--conversation-cache-disk-mib" ||
                 a == "--conversation-cache-tmpfs-mib" ||
                 a == "--conversation-cache-min-tokens" || a == "--ram-reserve-mib" || a == "--checkpoint-pool-mib") {
            const std::string value = next(a.c_str());
            int64_t number = 0;
            const auto result = std::from_chars(value.data(), value.data() + value.size(), number);
            const int64_t limit = a == "--conversation-cache-slots" || a == "--conversation-cache-min-tokens"
                                  ? INT32_MAX : INT64_MAX / (1024 * 1024);
            if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || number < 0 || number > limit) {
                moengine::log::error("moengine", "%s needs a nonnegative integer within range", a.c_str());
                return 2;
            }
            if (a == "--conversation-cache-mib") { o.conversation_cache_mib = number; o.conversation_cache_mib_given = true; }
            else if (a == "--conversation-cache-min-free-mib") { o.conversation_cache_min_free_mib = number; o.conversation_cache_min_free_mib_given = true; }
            else if (a == "--conversation-cache-disk-mib") o.conversation_cache_disk_mib = number;
            else if (a == "--conversation-cache-tmpfs-mib") o.conversation_cache_tmpfs_mib = number;
            else if (a == "--conversation-cache-min-tokens") o.conversation_cache_min_tokens = (int) number;
            else if (a == "--ram-reserve-mib") { o.ram_reserve_mib = number; o.ram_reserve_given = true; }
            else if (a == "--checkpoint-pool-mib") { o.checkpoint_pool_mib = number; o.checkpoint_pool_mib_given = true; }
            else { o.conversation_cache_slots = (int) number; o.conversation_cache_slots_given = true; }
        }
        else if (a == "--prompt-cache-root") {
            const std::string raw = next("--prompt-cache-root");
            int64_t v = 0;
            if (missing_val || !parse_i64(raw, v) || v < 0) {
                moengine::log::error("moengine", "--prompt-cache-root needs a nonnegative integer");
                return 2;
            }
            o.prompt_cache_root = v;
        }
        else if (a == "--stall-seconds") {
            const std::string raw = next("--stall-seconds");
            if (missing_val || !parse_i32_range(raw, o.stall_seconds, 0, INT32_MAX)) {
                moengine::log::error("moengine", "--stall-seconds needs a nonnegative integer");
                return 2;
            }
        }
        else if (a == "--turn-token") {
            const std::string raw = next("--turn-token");
            int64_t v = 0;
            if (missing_val || !parse_i64(raw, v) || v < 0) {
                moengine::log::error("moengine", "--turn-token needs a nonnegative integer");
                return 2;
            }
            o.turn_token = v;
            o.turn_token_given = true;
        }
        else if (a == "--tail-role-token") {
            const std::string raw = next("--tail-role-token");
            int64_t v = 0;
            if (missing_val || !parse_i64(raw, v) || v < 0) {
                moengine::log::error("moengine", "--tail-role-token needs a nonnegative integer");
                return 2;
            }
            o.tail_role_token = v;
        }
        else if (a == "--eos-ids") {
            std::string e;
            const std::string raw = next("--eos-ids");
            if (missing_val) return 2;
            if (!parse_i64_list(raw.c_str(), o.eos_ids, e)) { moengine::log::error("moengine", "--eos-ids: %s", e.c_str()); return 2; }
            o.stop_eos = true;
        }
        else if (a == "--peer-reserve-mib") {
            const std::string raw = next("--peer-reserve-mib");
            if (missing_val || !parse_i32_range(raw, o.peer_reserve_mib, 0, INT32_MAX)) {
                moengine::log::error("moengine", "--peer-reserve-mib needs a nonnegative integer");
                return 2;
            }
        }
        else if (a == "--steering-profile") {
            // NAME=PATH[:project|add], once per profile (a comma-separated list is one flag's worth of them).  Validated
            // here so a start with a typo'd profile names it now, not at the first request that steers with it.
            const std::string value = next("--steering-profile");
            std::vector<moengine::core::SteeringProfileSpec> specs;
            std::string e;
            const bool ok = moengine::core::parse_steering_profile_specs(value, specs, e);
            if (!ok) {
                moengine::log::error("moengine", "%s", e.c_str());
                return 2;
            }
            for (const moengine::core::SteeringProfileSpec& s : specs)   // canonical: the default mode is left implicit
                o.steering_profiles.push_back(s.name + "=" + s.path +
                                              (s.mode == moengine::core::kSteerAdditive ? ":add" : ""));
        }
        else if (a == "--lora-adapter") {
            const std::string value = next("--lora-adapter");
            std::vector<moengine::core::LoraAdapterSpec> specs;
            std::string e;
            if (!moengine::core::parse_lora_adapter_specs(value, specs, e)) {
                moengine::log::error("moengine", "%s", e.c_str());
                return 2;
            }
            for (const moengine::core::LoraAdapterSpec& s : specs)
                o.lora_adapters.push_back(s.name + "=" + s.path);
        }
        else if (a == "--expert-profile") o.expert_profile = next("--expert-profile");
        else if (a == "--expert-profile-save") o.expert_profile_save = next("--expert-profile-save");
        else if (a == "--resident-budget-gib") {
            const char* raw = next("--resident-budget-gib");
            char* end = nullptr;
            const double gib = std::strtod(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(gib) || !(gib > 0.0) || gib > (double) (UINT64_MAX >> 30)) {
                moengine::log::error("moengine generate", "--resident-budget-gib needs a finite number > 0");
                return 2;
            }
            o.resident_budget = (uint64_t) (gib * 1073741824.0);
            o.resident_budget_given = true;
        }
        else if (a == "--min-h2d-gbps") {
            const char* raw = next("--min-h2d-gbps");
            char* end = nullptr;
            const double gbps = std::strtod(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(gbps) || gbps < 0.0) {
                moengine::log::error("moengine", "--min-h2d-gbps needs a finite number >= 0");
                return 2;
            }
            o.min_h2d_gbps = gbps;
        }
        else if (a == "--vram-profile") {
            const std::string v = next("--vram-profile");
            if (v != "auto" && v != "16g") {
                moengine::log::error("moengine", "--vram-profile '%s': expected auto or 16g", v.c_str());
                return 2;
            }
            o.vram_profile = v;
        }
        else if (a == "--disable-mtp") o.disable_mtp = true;
        else if (a == "--kv-max-mib" || a == "--kv-pool-cap-mib") {
            const std::string raw = next(a.c_str());
            int64_t mib = 0;
            if (!parse_i64(raw, mib) || mib < 0 || mib > (INT64_MAX >> 20)) {
                moengine::log::error("moengine", "%s needs a nonnegative integer within range", a.c_str());
                return 2;
            }
            set_kv_cap_mib(o, mib);
        }
        else if (a == "--kv-max-tokens") {
            const std::string raw = next("--kv-max-tokens");
            int64_t toks = 0;
            if (!parse_i64(raw, toks) || toks < 0) {
                moengine::log::error("moengine", "--kv-max-tokens needs an integer >= 0");
                return 2;
            }
            o.kv_max_tokens = toks;
            o.kv_max_tokens_given = true;
        }
        else if (a == "--gpu-memory-utilization") {
            const std::string raw = next("--gpu-memory-utilization");
            char* end = nullptr;
            const double util = std::strtod(raw.c_str(), &end);
            if (end == raw.c_str() || *end != '\0' || !std::isfinite(util) || util < 0.10 || util > 0.98) {
                moengine::log::error("moengine", "--gpu-memory-utilization must be in [0.10, 0.98]");
                return 2;
            }
            o.gpu_memory_utilization = util;
        }
        else if (a == "--ram-utilization") {
            const std::string raw = next("--ram-utilization");
            char* end = nullptr;
            const double util = std::strtod(raw.c_str(), &end);
            if (end == raw.c_str() || *end != '\0' || !moengine::program::valid_ram_utilization(util)) {
                moengine::log::error("moengine", "--ram-utilization must be in [0.10, 0.95]");
                return 2;
            }
            o.ram_utilization = util;
        }
        else if (a == "--expert-cache-min-gib" || a == "--kv-vram-max-gib") {
            const std::string raw = next(a.c_str());
            char* end = nullptr;
            const double gib = std::strtod(raw.c_str(), &end);
            if (end == raw.c_str() || *end != '\0' || !std::isfinite(gib) || gib < 0.0 || gib > 1024.0) {
                moengine::log::error("moengine", "%s: GiB as a finite number 0..1024", a.c_str());
                return 2;
            }
            if (a == "--expert-cache-min-gib") o.expert_cache_min_gib = gib;
            else set_kv_cap_gib(o, gib);
        }
        else {
            // An unknown flag is an ERROR and not a warning: a typo'd `--max-neww` that silently generated 16
            // tokens would look like a working run.  A flag another model takes is unknown to this one.
            int code = 0;
            model::FlagArgs args(argc, argv, i);
            if (adapter == nullptr || !adapter->parse_flag(a, args, o, code)) {
                moengine::log::error("moengine", "unknown argument: %s", a.c_str());
                usage();
                return 2;
            }
            if (code != 0) return code;
        }
        }
        if (missing_val) return 2;
    }
    if (o.vram_profile == "16g") {
        // Composable 16 GiB consumer-card defaults: never silently re-quantizes weights.
        o.vision = false;
        o.vision_in_engine = false;
        o.vision_ssd = false;
        o.disable_mtp = true;
        if (!o.kv_max_bytes_given) set_kv_cap_mib(o, 3072);
        if (o.kv.empty()) o.kv = "nvfp4";
        moengine::log::info("moengine",
                          "vram-profile=16g: vision=off disable_mtp=on kv=%s kv_max_mib=%lld",
                          o.kv.c_str(), (long long) o.kv_max_mib);
    }
    if (o.ram_utilization > 0.0 && o.ram_reserve_given) {
        moengine::log::error("moengine", "--ram-utilization cannot be combined with --ram-reserve-mib");
        return 2;
    }
    if (o.ram_utilization > 0.0) {
        const uint64_t total_ram = moengine::platform::effective_total_memory();
        if (total_ram > 0) {
            moengine::program::RamBudgetInput rin{};
            rin.total_ram_bytes = total_ram;
            rin.ram_utilization = o.ram_utilization;
            rin.ram_reserve_mib = o.ram_reserve_mib;
            rin.ram_reserve_given = o.ram_reserve_given;
            rin.conversation_cache_mib = o.conversation_cache_mib;
            rin.conversation_cache_mib_given = o.conversation_cache_mib_given;
            rin.checkpoint_pool_mib = o.checkpoint_pool_mib;
            rin.checkpoint_pool_mib_given = o.checkpoint_pool_mib_given;
            const moengine::program::RamBudgetPlan rplan = moengine::program::resolve_ram_budget(rin);
            if (rplan.applied) {
                o.ram_reserve_mib = rplan.ram_reserve_mib;
                o.conversation_cache_mib = rplan.conversation_cache_mib;
                o.checkpoint_pool_mib = rplan.checkpoint_pool_mib;
                moengine::log::info("moengine",
                                    "ram-budget: ram_utilization=%.2f total_mib=%llu usable_mib=%llu "
                                    "ram_reserve_mib=%lld conversation_cache_mib=%lld checkpoint_pool_mib=%lld",
                                    o.ram_utilization, (unsigned long long) rplan.total_ram_mib,
                                    (unsigned long long) rplan.usable_ram_mib, (long long) o.ram_reserve_mib,
                                    (long long) o.conversation_cache_mib, (long long) o.checkpoint_pool_mib);
            }
        } else {
            moengine::log::warn("moengine", "--ram-utilization %.2f: host total RAM unavailable; keeping default RAM settings",
                                o.ram_utilization);
        }
    }
    moengine::platform::set_ram_reserve((uint64_t) o.ram_reserve_mib << 20);
    if (!o.conversation_cache_min_free_mib_given && (o.ram_utilization > 0.0 || o.ram_reserve_given)) {
        o.conversation_cache_min_free_mib = o.ram_reserve_mib;
    }
    if (o.serve && o.ram_reserve_mib == 0 && !o.gpu_plan)
        moengine::log::warn("moengine", "RAM guard off (--ram-reserve-mib 0): low RAM can stop the engine or the machine");
    // A model may resolve the context before pool_slots uses it for Qwen4Exp's elastic/fixed choice.
    if (adapter != nullptr)
        if (const auto code = adapter->resolve_context(o)) return code;
    if (adapter != nullptr && o.max_running_given) {
        const int limit = adapter->max_slots();
        if (limit <= 1) {
            moengine::log::error("moengine", "--max-num-seqs: %s runs one slot", adapter->arch());
            return 2;
        }
        if (o.max_running > limit) {
            moengine::log::error("moengine", "--max-num-seqs %d: %s supports at most %d slots",
                                 o.max_running, adapter->arch(), limit);
            return 2;
        }
    }
    // a model of several slots makes them from its KV pool (vLLM's max_num_seqs caps them); a model of one has no slot flags
    const int pooled = adapter != nullptr ? adapter->pool_slots(o) : 0;
    if (pooled == 0 && o.max_running > 1) {
        moengine::log::error("moengine", "--max-num-seqs %d: %s runs one slot", o.max_running, adapter != nullptr ? adapter->arch() : "this model");
        return 2;
    }
    if (pooled > 0) o.batch = o.max_running > 0 ? o.max_running : o.serve && pooled > 1 ? pooled : 0;
    if (o.gpu_memory_utilization > 0.0 && o.vram_reserve_given) {
        moengine::log::error("moengine", "--gpu-memory-utilization cannot be combined with --vram-reserve-mib");
        return 2;
    }
    if (o.gpu_memory_utilization > 0.0 || o.kv_max_bytes_given || o.kv_max_tokens_given) {
        moengine::log::info("moengine",
                            "kv-budget: gpu_memory_utilization=%.2f kv_max_mib=%lld kv_max_bytes=%llu kv_max_tokens=%lld expert_cache_min_gib=%.2f",
                            o.gpu_memory_utilization, (long long) o.kv_max_mib, (unsigned long long) o.kv_max_bytes,
                            (long long) o.kv_max_tokens, o.expert_cache_min_gib);
    }
    if (adapter != nullptr)
        if (const std::optional<int> code = adapter->finish_flags(o)) return code;
    if (adapter != nullptr && o.batch > adapter->max_slots()) {
        moengine::log::error("moengine", "--max-num-seqs %d: %s supports at most %d slots",
                             o.batch, adapter->arch(), adapter->max_slots());
        return 2;
    }
    if (o.batch < 0) {
        moengine::log::error("moengine", "--max-num-seqs %d: must be >= 0", o.batch);
        return 2;
    }
    if (!o.conversation_cache_slots_given) {
        o.conversation_cache_slots = std::max(16, o.batch * 4);
    }
    if ((o.conversation_cache_disk_mib > 0) != (!o.conversation_cache_dir.empty())) {
        moengine::log::error("moengine", "--conversation-cache-disk-mib > 0 and --conversation-cache-dir DIR must both be specified together");
        return 2;
    }
    if ((o.conversation_cache_tmpfs_mib > 0) != (!o.conversation_cache_tmpfs_dir.empty())) {
        moengine::log::error("moengine", "--conversation-cache-tmpfs-mib > 0 and --conversation-cache-tmpfs-dir DIR must both be specified together");
        return 2;
    }
    if (o.conversation_cache_disk_mib > 0 && o.conversation_cache_tmpfs_mib > 0) {
        moengine::log::error("moengine", "--conversation-cache-tmpfs-mib cannot be combined with --conversation-cache-disk-mib / --conversation-cache-dir");
        return 2;
    }
    if (o.stall_seconds < 0) {
        moengine::log::error("moengine", "--stall-seconds %d: a count of seconds, 0 = never", o.stall_seconds);
        return 2;
    }
    if (!o.kv_pool && o.batch <= 1) {
        moengine::log::error("moengine", "--kv-pool off takes --max-num-seqs 2 or more; with one slot leave it out (the default pool "
                                     "backs the slot's KV as its conversation grows)");
        return 2;
    }
    if (!o.kv.empty()) {
        if (const TransformPluginVTable* xform = moengine::plugins::PluginRegistry::instance().find_transform(o.kv)) {
            if ((xform->kind_flags & TRANSFORM_KIND_KV_CACHE) != 0u) {
                o.lossy.push_back({"--kv-cache-dtype " + o.kv,
                                   "lossy KV transform plugin '" + o.kv + "': " + xform->effect_summary});
            }
        }
    }
    if (!o.transforms.empty()) {
        // Deduplicate check (fail fast on duplicates or unknown transform plugins).
        std::vector<std::string> sorted_names = o.transforms;
        std::sort(sorted_names.begin(), sorted_names.end());
        for (size_t i = 0; i < sorted_names.size(); ++i) {
            if (sorted_names[i].empty()) {
                moengine::log::error("moengine", "--transform: empty transform name");
                return 2;
            }
            if (i > 0 && sorted_names[i] == sorted_names[i - 1]) {
                moengine::log::error("moengine", "--transform: duplicate transform '%s'", sorted_names[i].c_str());
                return 2;
            }
            if (moengine::plugins::PluginRegistry::instance().find_transform(sorted_names[i]) == nullptr) {
                moengine::log::error("moengine", "--transform: unknown transform plugin '%s' (load with --plugin or build with -DMOENGINE_PLUGINS=%s)",
                                     sorted_names[i].c_str(), sorted_names[i].c_str());
                return 2;
            }
        }
        moengine::Json cfg_root = moengine::Json::make_object();
        if (!o.transform_config.empty()) {
            std::string jerr;
            if (!moengine::parse_json(o.transform_config, cfg_root, jerr) || !cfg_root.is_object()) {
                moengine::log::error("moengine", "--transform-config: must be a valid JSON object (%s)", jerr.c_str());
                return 2;
            }
        }
        o.resolved_transforms.clear();
        if (sorted_names.size() == 1) {
            o.resolved_transforms.push_back({sorted_names[0], moengine::dump_json(cfg_root)});
        } else {
            // Multiple --transform flags require a keyed JSON object {"name": {...}}.
            for (const auto& [k, v] : cfg_root.members) {
                if (!std::binary_search(sorted_names.begin(), sorted_names.end(), k)) {
                    moengine::log::error("moengine", "--transform-config: key '%s' does not match any active --transform (multi-transform configs must be keyed by transform name)", k.c_str());
                    return 2;
                }
                if (!v.is_object()) {
                    moengine::log::error("moengine", "--transform-config: value for '%s' must be a JSON object", k.c_str());
                    return 2;
                }
            }
            for (const std::string& name : sorted_names) {
                const moengine::Json* sub = cfg_root.get(name);
                o.resolved_transforms.push_back({name, sub ? moengine::dump_json(*sub) : std::string("{}")});
            }
        }
        // Compute 64-bit FNV-1a transform_hash over sorted (name, canonical_config_json) pairs.
        uint64_t th = 14695981039346656037ull;
        auto mix_str = [&](const std::string& s) {
            for (unsigned char c : s) { th ^= c; th *= 1099511628211ull; }
            th ^= 0xFFu; th *= 1099511628211ull;
        };
        for (const auto& [name, cfg_s] : o.resolved_transforms) {
            mix_str(name);
            mix_str(cfg_s);
            const TransformPluginVTable* vt = moengine::plugins::PluginRegistry::instance().find_transform(name);
            if (vt != nullptr) {
                if (vt->tier != TRANSFORM_TIER_BIT_EXACT_REPACK) {
                    o.lossy.push_back({"--transform " + name,
                                       std::string(name) + ": " + (vt->effect_summary ? vt->effect_summary : "opt-in transform")});
                }
                if (vt->effect_summary && vt->effect_summary[0] != '\0') {
                    o.effect_summary += (o.effect_summary.empty() ? "" : "; ") + std::string(name) + ": " + vt->effect_summary;
                }
            }
        }
        o.transform_hash = th ? th : 1ull;
    } else if (!o.transform_config.empty()) {
        moengine::log::error("moengine", "--transform-config requires at least one --transform <name>");
        return 2;
    }
    if (!o.lossy.empty()) {
        moengine::log::warn("moengine", "lossy flags enabled, these flags will affect the accuracy of the served model");
        for (const auto& f : o.lossy) moengine::log::warn("moengine", "%s", f.effect.c_str());
    }
    return std::nullopt;
}

}  // namespace moengine::program::cli
