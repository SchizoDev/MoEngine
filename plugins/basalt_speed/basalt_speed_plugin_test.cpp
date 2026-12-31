// plugins/basalt_speed/basalt_speed_plugin_test.cpp - CPU unit tests for basalt_speed TransformPluginVTable v2.
// Authored by Gemini (Antigravity).
#include "moengine/plugins/transform_plugin.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" const TransformPluginVTable* moengine_transform_plugin_basalt_speed(void);

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

}  // namespace

int main() {
    const TransformPluginVTable* vt = moengine_transform_plugin_basalt_speed();
    check(vt != nullptr, "vtable non-null");
    check(vt->abi_version == MOENGINE_TRANSFORM_PLUGIN_ABI_VERSION, "ABI version == 2");
    check(vt->tier == TRANSFORM_TIER_LOSSY_APPROXIMATE, "tier == Lossy / approximate");
    check(std::strcmp(vt->name, "basalt_speed") == 0, "name == basalt_speed");
    check(vt->effect_summary != nullptr && vt->effect_summary[0] != '\0', "non-empty effect_summary");

    TransformPluginCtx ctx = nullptr;
    char err[256] = {};
    check(vt->create("{\"route_prior_lambda\": 2.5, \"route_tail_skip_rank\": 7, \"relaxed_drafting_p\": 0.5, \"kv_mode\": \"nvfp4\"}",
                     &ctx, err, sizeof(err)) == 0,
          "create with valid config");
    check(ctx != nullptr, "ctx non-null");

    // Priority 3: NemoChonk decode must NOT be overridden; Glimmer 1.5 / Inkling 2 prefill accepted.
    check(vt->supports_linear(ctx, "nemochonk", "dense_linear", ENGINE_FMT_BF16, 4096, 4096) == 0,
          "nemochonk linear override must be 0");
    check(vt->supports_linear(ctx, "muse_glimmer", "attn_prefill_qkv", ENGINE_FMT_NVFP4_BLK, 4096, 4096) == 1,
          "muse_glimmer attn_prefill must be 1");
    check(vt->supports_linear(ctx, "inkling2", "prefill_mlp", ENGINE_FMT_NVFP4_PLANES, 4096, 4096) == 1,
          "inkling2 prefill must be 1");

    // Priority 4: KV row bytes for nvfp4 (128/16 * 10 = 80 bytes).
    check(vt->kv_row_bytes(ctx, 128) == 80u, "nvfp4 kv_row_bytes(128) == 80");

    // Priority 2: relaxed_drafting accept/bypass rules.
    const float p_hi = 0.62f;
    const float p_lo = 0.25f;
    SpecVerifyHostDesc d_ok{&p_hi, 42, 0.8f, SPEC_VERIFY_NONE};
    SpecVerifyHostDesc d_lo{&p_lo, 42, 0.8f, SPEC_VERIFY_NONE};
    SpecVerifyHostDesc d_greedy{&p_hi, 42, 0.8f, SPEC_VERIFY_GREEDY};
    SpecVerifyHostDesc d_gram{&p_hi, 42, 0.8f, SPEC_VERIFY_GRAMMAR};
    SpecVerifyHostDesc d_bias{&p_hi, 42, 0.8f, SPEC_VERIFY_LOGIT_BIAS};
    SpecVerifyHostDesc d_t0{&p_hi, 42, 0.0f, SPEC_VERIFY_NONE};
    check(vt->spec_verify_accept_host(ctx, &d_ok) == 1, "accept when p >= threshold under sampling");
    check(vt->spec_verify_accept_host(ctx, &d_lo) == 0, "reject when p < threshold");
    check(vt->spec_verify_accept_host(ctx, &d_greedy) == 0, "bypass on greedy");
    check(vt->spec_verify_accept_host(ctx, &d_gram) == 0, "bypass on grammar");
    check(vt->spec_verify_accept_host(ctx, &d_bias) == 0, "bypass on logit_bias");
    check(vt->spec_verify_accept_host(ctx, &d_t0) == 0, "bypass on temp == 0");

    vt->destroy(ctx);

    // Invalid config must fail fast.
    TransformPluginCtx bad = nullptr;
    check(vt->create("{\"route_prior_lambda\": 99.0}", &bad, err, sizeof(err)) != 0, "reject lambda > 16");
    check(vt->create("{\"kv_mode\": \"invalid\"}", &bad, err, sizeof(err)) != 0, "reject unknown kv_mode");

    std::printf("plugin_basalt_speed_test: PASS\n");
    return 0;
}
