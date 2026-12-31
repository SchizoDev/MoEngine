// The flags Flash-Next takes on top of the common ones.
#include "models/qwen4exp/adapter.hpp"

#include "moengine/core/diag.hpp"
#include "moengine/log.hpp"
#include "moengine/model/flags.hpp"
#include "moengine/model/rope_flags.hpp"
#include "moengine/model/ple_flags.hpp"
#include "moengine/models/qwen4exp/options.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>

namespace moengine::models::qwen4exp {

bool parse_flag(const std::string& a, model::FlagArgs& args, Options& o, int& code) {
    if (model::parse_rope_flag(a, args, o.rope)) {}
    else if (a == "--prompt-cache-every") o.prompt_cache_every = std::max(0LL, std::atoll(args.next("--prompt-cache-every")));
    else if (a == "--dump-residual") o.dump_residual = args.next("--dump-residual");
    else if (a == "--dump-mixed") o.dump_mixed = args.next("--dump-mixed");
    else if (a == "--dump-routing") o.dump_routing = args.next("--dump-routing");
    else if (model::parse_ple_flag(a, args, o, code)) {}
    else if (a == "--kv") o.kv = args.next("--kv");
    else if (a == "--kv-resident") o.kv_resident = std::atoll(args.next("--kv-resident"));
    else if (a == "--kv-hybrid") o.kv_hybrid = args.next("--kv-hybrid");
    else if (a == "--no-capture") o.no_capture = true;
    else if (a == "--no-pool") o.no_pool = true;
    else if (a == "--diag-main-card-bits") moengine::core::diagnostics().main_card_bits = true;
    else if (a == "--diag-qsa-dump") moengine::core::diagnostics().qsa_dump_path = args.next("--diag-qsa-dump");
    else if (a == "--diag-fixed-experts") o.diag_fixed_experts = true;
    else if (a == "--stage-timing") o.stage_timing = true;
    else if (a == "--graph-only") { o.graph_only = true; o.generates = false; }
    else if (a == "--gpu-only-full") o.gpu_only_full = true;
    else if (a == "--prefill") {
        const std::string v = args.next("--prefill");
        o.prefill_given = true;
        o.prefill_auto = v == "auto" || v.rfind("auto:", 0) == 0;
        // auto:N (N = 16384, 32768, or 65536) lets auto take chunks above 8192
        const long long want_max = v.rfind("auto:", 0) == 0 ? std::atoll(v.c_str() + 5) : 8192;
        o.prefill_auto_fit = v == "auto";
        o.prefill_auto_max = o.prefill_auto_fit || want_max >= 65536 ? 65536
                             : want_max >= 32768                     ? 32768
                             : want_max >= 16384                     ? 16384
                                                                     : 8192;
        o.prefill_chunk = o.prefill_auto ? o.prefill_auto_max : std::atoll(v.c_str());
    }
    else if (a == "--vram-elastic") o.vram_elastic = true;
    else if (a == "--vram-segment-mib") o.vram_segment_mib = std::atoll(args.next("--vram-segment-mib"));
    else if (a == "--prefill-until") o.prefill_until = std::atoll(args.next("--prefill-until"));
    else if (a == "--spec") { o.spec = std::atoi(args.next("--spec")); o.spec_given = true; }
    else if (a == "--spec-oracle") o.spec_oracle = args.next("--spec-oracle");
    else if (a == "--spec-corrupt") o.spec_corrupt = std::atoi(args.next("--spec-corrupt"));
    else if (a == "--mtp-window") o.mtp_window = std::atoll(args.next("--mtp-window"));
    else if (a == "--adapt-every") { o.adapt_every = std::atoi(args.next("--adapt-every")); o.adapt_every_given = true; }
    else if (a == "--adapt-decay") { o.adapt_decay = (float) std::atof(args.next("--adapt-decay")); o.adapt_decay_set = true; }
    else if (a == "--prefill-cpu-share") o.prefill_cpu_share = std::atof(args.next("--prefill-cpu-share"));
    else if (a == "--short-read") o.short_read = std::max(0LL, std::atoll(args.next("--short-read")));
    else if (a == "--suffix-draft") o.suffix_draft = std::max(0, std::atoi(args.next("--suffix-draft")));
    else if (a == "--drafter") {
        o.drafter = args.next("--drafter");
        if (o.drafter != "mtp" && o.drafter != "dflash2") { moengine::log::error("moengine", "--drafter: mtp or dflash2"); { code = 2; return true; } }
    }
    else if (a == "--dflash2-weights") {
        o.dflash2_weights = args.next("--dflash2-weights");
        if (o.dflash2_weights != "bf16" && o.dflash2_weights != "nvfp4") {
            moengine::log::error("moengine", "--dflash2-weights: bf16 or nvfp4");
            { code = 2; return true; }
        }
    }
    else if (a == "--mtp-max-t") o.mtp_max_t = std::max(0, std::atoi(args.next("--mtp-max-t")));
    else if (a == "--control-vector") o.cvec_files.push_back({args.next("--control-vector"), 1.0f});
    else if (a == "--control-vector-scaled") {
        // FILE:SCALE, comma-separated; the LAST colon splits
        std::stringstream list(args.next("--control-vector-scaled"));
        std::string item;
        while (std::getline(list, item, ',')) {
            const size_t colon = item.rfind(':');
            char* end = nullptr;
            const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
            if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                moengine::log::error("moengine", "--control-vector-scaled: expected FILE:SCALE, got '%s'", item.c_str());
                { code = 2; return true; }
            }
            o.cvec_files.push_back({item.substr(0, colon), sc});
        }
    }
    else if (a == "--control-vector-layer-range") {
        o.cvec_first = std::atoi(args.next("--control-vector-layer-range"));
        o.cvec_last = std::atoi(args.next("--control-vector-layer-range"));
    }
    else if (a == "--cvec-mode") {
        const std::string m = args.next("--cvec-mode");
        if (m == "project") o.cvec_mode = 0;
        else if (m == "add") o.cvec_mode = 1;
        else { moengine::log::error("moengine", "--cvec-mode: add or project, got '%s'", m.c_str()); { code = 2; return true; } }
    }
    else if (a == "--cvec-dir") {
        const std::string d = args.next("--cvec-dir");
        if (d == "per-layer") o.cvec_single = -1;
        else if (d.rfind("single:", 0) == 0) o.cvec_single = std::atoi(d.c_str() + 7);
        else { moengine::log::error("moengine", "--cvec-dir: per-layer or single:L, got '%s'", d.c_str()); { code = 2; return true; } }
    }
    else if (a == "--adapt-swaps") o.adapt_swaps = std::atoi(args.next("--adapt-swaps"));
    else if (a == "--peer-exclusive") { o.peer_exclusive = true; o.peer_exclusive_given = true; }
    else if (a == "--peer-adapt-swaps") o.peer_adapt_swaps = std::atoi(args.next("--peer-adapt-swaps"));
    else if (a == "--expert-profile-save") o.expert_profile_save = args.next("--expert-profile-save");
    else if (a == "--gpu-stages") o.gpu_stages = true;
    else if (a == "--mmap-experts") o.mmap_experts = true;
    else if (a == "--shared-expert-arena") o.shared_expert_arena = args.next("--shared-expert-arena");
    else if (a == "--resident-cpu-experts") o.resident_cpu_experts = true;
    else if (a == "--resident-experts") {
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
    }
    else if (a == "--stats") o.stats = true;
    else if (a == "--profile") moengine::core::diagnostics().profile = true;
    else if (a == "--wait-stats") moengine::core::diagnostics().wait_stats = true;
    else if (a == "--force-zero-doorbell") moengine::core::diagnostics().zero_doorbell = true;
    else if (a == "--decode-timing") moengine::core::diagnostics().decode_timing = true;
    else if (a == "--draft-log") moengine::core::diagnostics().draft_log = args.next("--draft-log");
    else if (a == "--exp") {
        const std::string list = args.next("--exp");   // NAME=VALUE[,NAME=VALUE...]
        for (size_t at = 0; at < list.size();) {
            size_t end = list.find(',', at);
            if (end == std::string::npos) end = list.size();
            const std::string kv = list.substr(at, end - at);
            at = end + 1;
            const size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) { moengine::log::error("moengine generate", "--exp needs NAME=VALUE"); { code = 2; return true; } }
            moengine::core::diagnostics().exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
        }
    }
    else return false;
    return true;
}

std::optional<int> finish_flags(Options& o) {
    if (o.diag_gpu_check) {
        moengine::log::error("moengine generate", "--diag-gpu-check is unavailable for this legacy serving path");
        return 2;
    }
    // --disable-mtp (and the 16g profile's choice of it): the pack's drafter is not loaded at all, so the load neither
    // sizes nor allocates its head.  The verify window stays as asked for and drafts from the prompt lookup; a start that
    // gave no --spec takes the one-token window serve runs without a drafter, and a generate run the window it requires.
    if (o.disable_mtp) {
        o.mtp.clear();
        o.dflash2.clear();
        o.drafter.clear();
        if (!o.spec_given) o.spec = o.serve ? 1 : 8;   // 8: the pack's own drafter window
        o.spec_given = true;                          // planned_spec keeps that window whatever the pack holds
    }
    if (o.diag_batch_check) o.serve = true;   // the batch slots exist in the serving engine, which runs the check
    // every request is served in a slot; a K/V whose attention has no batch kernels (rotated 4-bit and K8Vx formats) runs
    // each slot's window on the verifier's solo path, the slots taking turns
    if (o.serve) o.batch = std::max(o.batch, 1);
    if (o.resident_budget_given) {   // the resident mode with a RAM budget
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = true;
        o.resident_headroom = 0;
    }
    if (o.kv.empty() || o.kv == "auto") o.kv = "bf16";
    if (o.kv != "bf16" && o.kv != "fp16" && o.kv != "int8" && o.kv != "q4_0" && o.kv != "nvfp4" && o.kv != "k8v4" &&
        o.kv != "k8v5") {
        moengine::log::error("moengine generate", "--kv-cache-dtype must be auto, bf16, fp16, int8, q4_0, nvfp4, k8v4 or k8v5");
        return 2;
    }
    auto record_lossy = [&](const std::string& flag, const std::string& effect) {
        for (const auto& existing : o.lossy) {
            if (existing.flag == flag) return;
        }
        o.lossy.push_back({flag, effect});
    };
    if (o.kv == "nvfp4") {
        record_lossy("--kv-cache-dtype nvfp4",
                     "QAT-trained uniform NVFP4 QSA KV cache (E2M1 + per-16 E4M3, paired with fp8_e4m3 indexer) vs bf16 serving default");
    } else if (o.kv == "int8" || o.kv == "q4_0" || o.kv == "k8v4" || o.kv == "k8v5") {
        record_lossy("--kv-cache-dtype " + o.kv,
                     "non-native PTQ --kv-cache-dtype " + o.kv + " quantizes QSA KV cache relative to bf16 serving default");
    }
    if (!o.kv_hybrid.empty() && o.kv_hybrid != "off") {
        record_lossy("--kv-hybrid " + o.kv_hybrid,
                     "MoEngine heuristic --kv-hybrid " + o.kv_hybrid + " applies per-layer quantized QSA KV cache");
    }
    return std::nullopt;
}

}  // namespace moengine::models::qwen4exp
