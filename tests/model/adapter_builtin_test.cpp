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

    // Unsupported flags are refused through the model's own parser.
    const auto parse_code = [](const model::ModelAdapter& a, std::vector<std::string> words) {
        const auto o = a.make_options();
        words.insert(words.begin(), "moengine");
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        for (int i = 1; i < (int) argv.size(); ++i) {
            int code = 0;
            model::FlagArgs args((int) argv.size(), argv.data(), i);
            if (!a.parse_flag(argv[i], args, *o, code) || code != 0) return code ? code : 2;
        }
        (void) a.finish_flags(*o);
        return 0;
    };
    if (const model::ModelAdapter* q = model::find_adapter("qwen4exp")) {
        check(parse_code(*q, {}) == 0, "qwen4exp accepts a default start");
        check(parse_code(*q, {"--relaxed-drafting"}) == 2, "qwen4exp refuses --relaxed-drafting");
        check(parse_code(*q, {"--route-tail-skip", "7"}) == 2, "qwen4exp refuses --route-tail-skip");
        check(parse_code(*q, {"--route-prior", "1.5"}) == 2, "qwen4exp refuses --route-prior");
    }
    if (const model::ModelAdapter* h = model::find_adapter("hy4flash")) {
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
