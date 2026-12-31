#include "moengine/models/qwen4exp/shared_names.hpp"
#include "options.hpp"
#include "../../../program/cli/help.hpp"

#include "moengine/core/model_file.hpp"
#include "moengine/model/ple_flags.hpp"
#include "moengine/model/rope_flags.hpp"
#include "moengine/kernels/sampler.hpp"
#include "moengine/log.hpp"
#include "moengine/models/qwen4exp/options.hpp"
#include "moengine/program/context.hpp"

#include <algorithm>
#include <cmath>

namespace moengine::models::qwen4exp::cli {

std::string profile_key(const moengine::core::Json& meta) {
    using T = moengine::core::Json::Type;
    const moengine::core::Json* kv = meta.get("gguf_kv");
    const moengine::core::Json* arch = kv ? kv->get("general.architecture") : nullptr;
    if (arch == nullptr || !arch->is_string() || arch->s.empty()) return {};
    const moengine::core::Json* nl = kv->get(arch->s + ".block_count");
    const moengine::core::Json* ne = kv->get(arch->s + ".expert_count");
    if (nl == nullptr || ne == nullptr || nl->type != T::Int || ne->type != T::Int || nl->neg || ne->neg) return {};
    return arch->s + "-" + std::to_string(nl->u64()) + "x" + std::to_string(ne->u64());
}

std::vector<std::string> shipped_profiles(const std::string& key) {
    if (key != "qwen4exp-48x512") return {};
    return {key + ".prof"};
}

std::optional<int> resolve_model_options(Options& o, bool multi_gpu) {
    // Built-in defaults for what is given nowhere: the fastest settings that need no knowledge of the machine.
    // Speculation needs the pack's drafter; prompt chunks are sized from what the expert cache can lend; the experts
    // the GPU does not hold go to page-locked RAM when they fit (a plain file mapping when not); the adaptive tier
    // of a server on one card runs a round every window.  An explicit flag always wins.
    if (!o.spec_given && (!o.mtp.empty() || !o.dflash2.empty())) o.spec = 8;
    if (!o.prefill_given) {
        o.prefill_auto = o.prefill_auto_fit = true;
        o.prefill_auto_max = 65536;
        o.prefill_chunk = o.prefill_auto_max;
    }
    if (!o.mmap_experts && !o.resident_cpu_experts && o.shared_expert_arena.empty() && !o.expert_profile.empty()) {
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
    }
    if (!o.adapt_every_given && o.serve && !multi_gpu) o.adapt_every = 1;
    if (o.mmap_experts && !o.shared_expert_arena.empty()) {
        moengine::log::error("moengine generate", "--shared-expert-arena backs the resident arena and cannot be used with --mmap-experts");
        return 2;
    }
    if (o.resident_cpu_experts && !o.mmap_experts) {
        moengine::log::error("moengine generate", "--resident-cpu-experts requires --mmap-experts");
        return 2;
    }
    return std::nullopt;
}

std::optional<int> prepare_input_options(Options& o) {
    bool have_tokens = !o.tokens.empty();
    if (o.prefill_auto && o.expert_profile.empty()) {
        o.prefill_auto = false;       // nothing to lend from: the buffers are reserved for the session, so keep them small
        o.prefill_chunk = 2048;
    }
    if (!have_tokens && o.serve) {   // requests bring their own tokens
        o.tokens = {o.turn_token};
        o.max_new = 1;
        have_tokens = true;
        o.stop_eos = true;
    }
    if (!have_tokens) {
        moengine::log::error("moengine generate", "--tokens is required (this build has no tokenizer; see the "
                             "header of src/program/generate.cpp)");
        usage();
        return 2;
    }

    if (const auto code = moengine::model::finish_ple_flags(o, "moengine generate")) return code;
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

std::optional<int> validate_generation_options(const Options& o, bool multi_gpu, int min_vram_reserve_mib) {
    // positions, cells and pooled-block indices are cast to int32 on the device path.
    if (o.max_context > moengine::program::kSingleSequenceContextCapacity) {
        moengine::log::error("moengine generate", "--max-model-len %lld exceeds the supported maximum of %lld tokens "
                             "(single-sequence capacity)", (long long) o.max_context,
                             (long long) moengine::program::kSingleSequenceContextCapacity);
        return 2;
    }
    if (o.max_new <= 0 || o.max_context <= 0 || o.max_new > o.max_context ||
        o.tokens.size() > (size_t) (o.max_context - o.max_new)) {
        moengine::log::error("moengine generate", "positive --max-new and --max-context must fit the prompt and generation");
        return 2;
    }
    if (const auto code = moengine::model::check_rope_flags(o.rope, "moengine generate")) return code;
    if (!std::isfinite(o.temperature) || o.temperature < 0 || !std::isfinite(o.top_p) ||
        o.top_p <= 0 || o.top_p > 1 || o.top_k < 0 || o.expert_cache < -1 ||
        o.pool_workers < 0) {
        moengine::log::error("moengine generate", "invalid sampling or resource parameter");
        return 2;
    }
    if (!(o.prefill_cpu_share >= 0.0 && o.prefill_cpu_share <= 1.0)) {
        moengine::log::error("moengine generate", "--prefill-cpu-share must be a number from 0 to 1");
        return 2;
    }
    if (o.vram_reserve_given && o.vram_reserve_mib < min_vram_reserve_mib) {
        moengine::log::error("moengine", "--vram-reserve-mib %d leaves less VRAM free than the engine needs once "
                             "everything is loaded; the smallest safe value is %d", o.vram_reserve_mib, min_vram_reserve_mib);
        return 2;
    }
    if (o.peer_exclusive && (o.peer_device < 1 || !o.resident_cpu_experts || !o.serve)) {
        moengine::log::error("moengine generate", "--peer-exclusive needs a second GPU (--gpu 0,1 --gpu-mode peer), --resident-experts and --serve");
        return 2;
    }
    if (o.peer_exclusive && o.peer_devices.size() > 1) {
        moengine::log::error("moengine generate", "--peer-exclusive runs with one peer card (--gpu 0,1 --gpu-mode peer)");
        return 2;
    }

    // The whole-model graph measurements replay every layer through CUDA0's session, which a layer split carves to
    // CUDA0's own range - the answer would read another stage's state.  Refused here rather than at the call, so
    // the reason is visible before the model is loaded.
    if (multi_gpu && (o.gpu_only_full || o.gpu_stages)) {
        moengine::log::error("moengine generate", "--gpu-only-full and --gpu-stages replay the whole model through one "
                             "session, which a layer split does not have; run them on one GPU (--gpu 0)");
        return 2;
    }

    return std::nullopt;
}

std::optional<int> validate_kv_streaming(const Options& o) {
    if (o.kv_resident < 0) {
        moengine::log::error("moengine generate", "--kv-resident must be >= 0");
        return 2;
    }
    if (o.kv == "k8v4" && o.kv_resident > 0) {
        moengine::log::error("moengine generate", "--kv %s does not support --kv-resident streaming (yet)", o.kv.c_str());
        return 2;
    }
    const KvHybridPolicy& plan = o.kv_hybrid_plan;
    if (!plan.off() && (o.kv == "k8v4" || o.kv == "k8v5")) {
        moengine::log::error("moengine generate", "--kv-hybrid gives each attention layer fp16, int8 or nvfp4; it does "
                             "not combine with --kv %s, which splits K and V", o.kv.c_str());
        return 2;
    }
    // KV streaming stages every layer's blocks through ONE host pool laid out as the first layer's format (prefill's
    // take_stage), so a plan that mixes formats cannot stream. A uniform plan is the format --kv would have named.
    if (!plan.off() && plan.distinct() > 1 && o.kv_resident > 0) {
        moengine::log::error("moengine generate", "--kv-resident streams every attention layer through one host pool, so it "
                             "needs one KV format: --kv-hybrid %s mixes %lld (use a uniform spec, or drop --kv-resident)",
                             plan.spec.c_str(), (long long) plan.distinct());
        return 2;
    }
    return std::nullopt;
}

bool normalize_speculation_options(Options& o) {
    // --serve with --spec 0 or 1: no speculation.  The drafter is not loaded, prompt lookup is off, and every step
    // is a one-token window through the verify path.
    const bool no_spec = o.serve && o.spec < 2;
    if (no_spec) {
        o.spec = 1;   // one-token windows; the verifier is still sized for 2 or more tokens
        o.suffix_draft = 0;
        o.mtp.clear();
        o.dflash2.clear();
    }
    // Prompt lookup (the suffix drafter, on by default): the MTP keeps its --spec windows and a lookup window may be
    // up to 2 tokens longer (at most the verifier width); the draft policy (moengine/spec/draft_policy.hpp) takes one only where it pays.
    // --suffix-draft 0 turns it off.
    if (o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t == 0) {
        o.mtp_max_t = o.spec;
        o.spec = std::min(o.spec + 2, 8);   // kVerifySegMaxT
    }
    return no_spec;
}

moengine::kernels::SamplerParams sampling_options(const Options& o) {
    moengine::kernels::SamplerParams sp;
    sp.greedy = o.greedy;
    sp.seed = o.seed;
    sp.top_k = o.top_k;
    sp.top_p = o.top_p;
    sp.temperature = o.temperature;
    // what this run actually samples with (the speculative loop below gets the same parameters); serve samples
    // per request instead
    if (!o.serve) {
        if (sp.greedy || sp.temperature <= 0.0f)
            moengine::log::info("moengine generate", "sampling greedy");
        else
            moengine::log::info("moengine generate", "sampling temperature=%g top_k=%d top_p=%g seed=%llu",
                         (double) sp.temperature, sp.top_k > 0 && sp.top_k < 64 ? sp.top_k : 64, (double) sp.top_p,
                         (unsigned long long) sp.seed);
    }


    return sp;
}

}  // namespace moengine::models::qwen4exp::cli
