// tests/model/adapter_builtin_test.cpp - the program's own registration: every adapter the build holds, once each,
// and refusal of unsupported flags. Linking the models needs the CUDA runtime, so this runs where that is
// installed; no GPU work.
#include "moengine/core/diag.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/model/flags.hpp"
#include "moengine/models/builtin.hpp"
#include "moengine/program/options.hpp"

#include <cstdio>
#include <string>
#include <vector>

int main() {
    using namespace moengine;
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        if (!ok) ++failures;
    };
    models::register_builtin_models();
    models::register_builtin_models();
    // MOENGINE_MODELS decides which adapters exist: the current Core build holds qwen4exp, nemochonk, muse_glimmer, hy4flash and inkling2.
    check(model::find_adapter("qwen4exp") != nullptr, "qwen4exp is registered");
    check(model::find_adapter("nemochonk") != nullptr, "nemochonk is registered");
    check(model::find_adapter("muse_glimmer") != nullptr, "muse_glimmer is registered");
    check(model::find_adapter("hy4flash") != nullptr, "hy4flash is registered");
    check(model::find_adapter("inkling2") != nullptr, "inkling2 is registered");
    check(model::find_adapter("deepseek41") == nullptr, "out-of-scope deepseek41 is not registered");
    check(model::find_adapter("glm5next") == nullptr, "out-of-scope glm5next is not registered");
    check(model::adapter_names().size() == 5, "registering twice keeps one adapter per built model");

    // Helper that parses adapter flags, runs finish_flags(), and returns {exit_code, options}.
    const auto run_flags = [](const model::ModelAdapter& a, std::vector<std::string> words, std::string kv_override = "") {
        auto o = a.make_options();
        if (!kv_override.empty()) o->kv = std::move(kv_override);
        words.insert(words.begin(), "moengine");
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        for (int i = 1; i < (int) argv.size(); ++i) {
            int code = 0;
            model::FlagArgs args((int) argv.size(), argv.data(), i);
            if (!a.parse_flag(argv[i], args, *o, code) || code != 0) return std::pair{code ? code : 2, std::move(o)};
        }
        if (const auto fin = a.finish_flags(*o)) return std::pair{*fin, std::move(o)};
        return std::pair{0, std::move(o)};
    };
    const auto parse_code = [&](const model::ModelAdapter& a, std::vector<std::string> words) {
        return run_flags(a, std::move(words)).first;
    };

    // Every built-in model must start with empty o.lossy by default and refuse removed routing/drafting flags.
    for (const char* name : {"qwen4exp", "nemochonk", "muse_glimmer", "hy4flash", "inkling2"}) {
        const model::ModelAdapter* a = model::find_adapter(name);
        if (!a) continue;
        auto [rc, o] = run_flags(*a, {});
        check(rc == 0 && o->lossy.empty(), (std::string(name) + " default start succeeds with empty o.lossy").c_str());
        check(parse_code(*a, {"--relaxed-drafting"}) == 2, (std::string(name) + " refuses --relaxed-drafting").c_str());
        check(parse_code(*a, {"--route-tail-skip", "7"}) == 2, (std::string(name) + " refuses --route-tail-skip").c_str());
        check(parse_code(*a, {"--route-prior", "1.5"}) == 2, (std::string(name) + " refuses --route-prior").c_str());
    }

    if (const model::ModelAdapter* q = model::find_adapter("qwen4exp")) {
        auto [rc_def, o_def] = run_flags(*q, {});
        check(rc_def == 0 && o_def->kv == "bf16" && o_def->lossy.empty(), "qwen4exp defaults to bf16 KV with empty o.lossy");
        auto [rc_bad, o_bad] = run_flags(*q, {}, "fp8");
        check(rc_bad == 2, "qwen4exp refuses unsupported --kv-cache-dtype fp8 (no silent aliasing)");
        auto [rc_q, o_q] = run_flags(*q, {}, "int8");
        check(rc_q == 0 && o_q->lossy.size() == 1, "qwen4exp --kv-cache-dtype int8 registers in o.lossy");
    }
    if (const model::ModelAdapter* n = model::find_adapter("nemochonk")) {
        auto [rc_def, o_def] = run_flags(*n, {});
        check(rc_def == 0 && o_def->kv == "auto" && o_def->lossy.empty(), "nemochonk defaults to auto KV with empty o.lossy");
        auto [rc_bf16, o_bf16] = run_flags(*n, {}, "bf16");
        check(rc_bf16 == 0 && o_bf16->lossy.empty(), "nemochonk accepts --kv-cache-dtype bf16 with empty o.lossy");
        auto [rc_fp8, o_fp8] = run_flags(*n, {}, "fp8");
        check(rc_fp8 == 0 && o_fp8->lossy.empty(), "nemochonk accepts checkpoint-native --kv-cache-dtype fp8");
        auto [rc_bad, o_bad] = run_flags(*n, {}, "int8");
        check(rc_bad == 2, "nemochonk refuses unsupported --kv-cache-dtype int8 (no silent aliasing)");
    }
    if (const model::ModelAdapter* m = model::find_adapter("muse_glimmer")) {
        auto [rc_def, o_def] = run_flags(*m, {});
        check(rc_def == 0 && o_def->kv == "bf16" && o_def->lossy.empty(), "muse_glimmer defaults to bf16 KV with empty o.lossy");
        auto [rc_fp8, o_fp8] = run_flags(*m, {}, "fp8");
        check(rc_fp8 == 2, "muse_glimmer refuses --kv-cache-dtype fp8 (no silent aliasing)");
        auto [rc_k8v5, o_k8v5] = run_flags(*m, {}, "k8v5");
        check(rc_k8v5 == 2, "muse_glimmer refuses --kv-cache-dtype k8v5");
        for (const char* mode : {"int8", "nvfp4", "hybrid"}) {
            auto [rc_q, o_q] = run_flags(*m, {}, mode);
            check(rc_q == 0 && o_q->lossy.size() == 1 && o_q->lossy[0].flag == std::string("--kv-cache-dtype ") + mode,
                  (std::string("muse_glimmer --kv-cache-dtype ") + mode + " registers in o.lossy").c_str());
        }
    }
    if (const model::ModelAdapter* i2 = model::find_adapter("inkling2")) {
        auto [rc_def, o_def] = run_flags(*i2, {});
        check(rc_def == 0 && o_def->kv == "bf16" && o_def->lossy.empty(), "inkling2 defaults to bf16 KV with empty o.lossy");
        auto [rc_fp8, o_fp8] = run_flags(*i2, {}, "fp8");
        check(rc_fp8 == 0 && o_fp8->lossy.size() == 1 && o_fp8->lossy[0].flag == "--kv-cache-dtype fp8",
              "inkling2 --kv-cache-dtype fp8 registers in o.lossy");
        auto [rc_e4m3, o_e4m3] = run_flags(*i2, {}, "fp8_e4m3");
        check(rc_e4m3 == 0 && o_e4m3->lossy.size() == 1 && o_e4m3->lossy[0].flag == "--kv-cache-dtype fp8",
              "inkling2 --kv-cache-dtype fp8_e4m3 registers in o.lossy");
        auto [rc_bad, o_bad] = run_flags(*i2, {}, "int8");
        check(rc_bad == 2, "inkling2 refuses unsupported --kv-cache-dtype int8 (no silent aliasing)");
    }
    if (const model::ModelAdapter* h = model::find_adapter("hy4flash")) {
        auto [rc_def, o_def] = run_flags(*h, {});
        check(rc_def == 0 && o_def->kv == "bf16" && o_def->lossy.empty(), "hy4flash defaults to bf16 KV with empty o.lossy");
        auto [rc_fp8, o_fp8] = run_flags(*h, {}, "fp8");
        check(rc_fp8 == 2, "hy4flash refuses --kv-cache-dtype fp8 (kv_scale_policy: forbidden)");
        auto [rc_int8, o_int8] = run_flags(*h, {}, "int8");
        check(rc_int8 == 2, "hy4flash refuses --kv-cache-dtype int8 (no silent aliasing)");
        auto& d = core::diagnostics();
        check(!d.hy4_vision_cpu && d.hy4_decode_graph == core::Diag::TriState::Auto &&
                  d.hy4_graph_max_t == 1 && !d.hy4_l2_prefetch,
              "hy4flash diag flags default to off/auto/1/false");
        check(parse_code(*h, {"--diag-hy4-vision-cpu", "--diag-hy4-decode-graph", "on",
                              "--diag-hy4-graph-max-t", "4", "--diag-hy4-l2-prefetch"}) == 0,
              "hy4flash accepts valid --diag-hy4-* flags");
        check(d.hy4_vision_cpu && d.hy4_decode_graph == core::Diag::TriState::On &&
                  d.hy4_graph_max_t == 4 && d.hy4_l2_prefetch,
              "hy4flash --diag-hy4-* flags populate core::diagnostics()");
        check(parse_code(*h, {"--diag-hy4-decode-graph", "maybe"}) == 2,
              "hy4flash rejects invalid --diag-hy4-decode-graph value");
        check(parse_code(*h, {"--diag-hy4-graph-max-t", "99"}) == 2,
              "hy4flash rejects out-of-range --diag-hy4-graph-max-t");
        check(parse_code(*h, {"--diag-hy4-graph-max-t", "-1"}) == 2,
              "hy4flash rejects negative --diag-hy4-graph-max-t");
        d.hy4_vision_cpu = false;
        d.hy4_decode_graph = core::Diag::TriState::Auto;
        d.hy4_graph_max_t = 1;
        d.hy4_l2_prefetch = false;
    }
    return failures ? 1 : 0;
}
