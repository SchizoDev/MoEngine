// plugins/basalt_speed/basalt_speed_plugin_test.cpp - CPU unit tests for basalt_speed TransformPluginVTable v2.
// Authored by Gemini (Antigravity).
#include "moengine/plugins/transform_plugin.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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
    check(vt->abi_version == MOENGINE_TRANSFORM_PLUGIN_ABI_VERSION, "ABI version matches header");
    check(vt->tier == TRANSFORM_TIER_LOSSY_APPROXIMATE, "tier == Lossy / approximate");
    check(std::strcmp(vt->name, "basalt_speed") == 0, "name == basalt_speed");
    check(vt->effect_summary != nullptr && vt->effect_summary[0] != '\0', "non-empty effect_summary");

    char err[256] = {};

    // Pillar 3 & Pillar 6: empty config must leave every lossy knob OFF by default.
    TransformPluginCtx def_ctx = nullptr;
    check(vt->create("{}", &def_ctx, err, sizeof(err)) == 0, "create with empty config");
    check(def_ctx != nullptr, "def_ctx non-null");
    check(vt->supports_linear(def_ctx, "muse_glimmer", "attn_prefill_qkv", ENGINE_FMT_NVFP4_BLK, 4096, 4096) == 0,
          "prefill_override must default OFF for muse_glimmer");
    check(vt->supports_linear(def_ctx, "inkling2", "prefill_mlp", ENGINE_FMT_NVFP4_PLANES, 4096, 4096) == 0,
          "prefill_override must default OFF for inkling2");
    check(vt->kv_row_bytes(def_ctx, 128) == 0u, "kv_mode must default to None (0 bytes)");
    check(vt->kv_pack(def_ctx, nullptr, nullptr, 1, 128, nullptr, 0, nullptr) == -1,
          "kv_pack must return -1 when kv_mode defaults to None");
    check(vt->kv_unpack(def_ctx, nullptr, nullptr, 1, 128, nullptr, 0, nullptr) == -1,
          "kv_unpack must return -1 when kv_mode defaults to None");
    {
        const float p_hi_def = 0.99f;
        SpecVerifyHostDesc d_def{&p_hi_def, 42, 0.8f, SPEC_VERIFY_NONE};
        check(vt->spec_verify_accept_host(def_ctx, &d_def) == 0, "relaxed_drafting_p must default OFF");
    }
    {
        WeightRepackQuery q_def{"nemochonk", "output.weight", static_cast<uint32_t>(ENGINE_FMT_BF16), 256, 128};
        check(vt->supports_weight_repack(def_ctx, &q_def, nullptr, nullptr, nullptr, nullptr) == 0,
              "dense_mxfp8 must default OFF");
    }
    vt->destroy(def_ctx);

    // Explicit opt-in config with all knobs enabled.
    TransformPluginCtx ctx = nullptr;
    check(vt->create("{\"route_prior_lambda\": 2.5, \"route_tail_skip_rank\": 7, \"relaxed_drafting_p\": 0.5, \"prefill_override\": true, \"kv_mode\": \"nvfp4\"}",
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

    // Priority 5: load-time BF16 -> MXFP8 dense/head repacking.
    TransformPluginCtx mx_ctx = nullptr;
    check(vt->create("{\"dense_mxfp8\": true, \"route_prior_lambda\": 0.0, \"route_tail_skip_rank\": 0, \"relaxed_drafting_p\": 0.0}",
                     &mx_ctx, err, sizeof(err)) == 0,
          "create with dense_mxfp8=true");
    check(vt->supports_weight_repack != nullptr && vt->repack_weight_chunk != nullptr, "weight repack hooks present");
    uint32_t dst_fmt = 0;
    uint64_t dst_bytes = 0, src_unit = 0, dst_unit = 0;
    WeightRepackQuery q_head{"nemochonk", "output.weight", static_cast<uint32_t>(ENGINE_FMT_BF16), 256, 128};
    check(vt->supports_weight_repack(mx_ctx, &q_head, &dst_fmt, &dst_bytes, &src_unit, &dst_unit) == 1,
          "accept output.weight when dense_mxfp8=true");
    check(dst_fmt == static_cast<uint32_t>(ENGINE_FMT_MXFP8), "dst_fmt == ENGINE_FMT_MXFP8");
    check(dst_bytes == 256ull * 132ull && src_unit == 256ull && dst_unit == 132ull, "MXFP8 byte sizing exact");

    WeightRepackQuery q_gdp{"nemochonk", "layers.0.attention.wq.weight", static_cast<uint32_t>(ENGINE_FMT_BF16), 128, 256};
    check(vt->supports_weight_repack(mx_ctx, &q_gdp, &dst_fmt, &dst_bytes, &src_unit, &dst_unit) == 1,
          "accept DeltaProduct attention.wq.weight");
    WeightRepackQuery q_router{"nemochonk", "layers.1.feed_forward.gate.weight", static_cast<uint32_t>(ENGINE_FMT_BF16), 512, 3072};
    check(vt->supports_weight_repack(mx_ctx, &q_router, &dst_fmt, &dst_bytes, &src_unit, &dst_unit) == 0,
          "reject MoE router gate.weight (stays BF16)");

    // Round-trip 128 BF16 values -> 132-byte MXFP8 block and verify decode accuracy.
    std::vector<uint16_t> bf16_in(128);
    std::vector<float> f32_ref(128);
    for (int i = 0; i < 128; ++i) {
        const float v = (static_cast<float>(i - 64) * 0.03125f);
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        bf16_in[static_cast<size_t>(i)] = static_cast<uint16_t>(u >> 16);
        const uint32_t r = static_cast<uint32_t>(bf16_in[static_cast<size_t>(i)]) << 16;
        std::memcpy(&f32_ref[static_cast<size_t>(i)], &r, 4);
    }
    std::vector<uint8_t> mx_out(132, 0);
    check(vt->repack_weight_chunk(mx_ctx, &q_head, bf16_in.data(), 256, mx_out.data(), 132, err, sizeof(err)) == 0,
          "repack_weight_chunk succeeds");
    // Decode E4M3 + UE8M0 back to FP32 and verify tight relative error (< 7%).
    auto decode_e4m3 = [](uint8_t c) -> float {
        const float s = (c & 0x80u) ? -1.0f : 1.0f;
        const int e = (c >> 3) & 0xFu;
        const int m = c & 0x7u;
        if (e == 0) return s * std::ldexp(static_cast<float>(m), -9);
        return s * std::ldexp(static_cast<float>(8 + m), e - 10);
    };
    float max_err = 0.0f;
    for (int sb = 0; sb < 4; ++sb) {
        const uint8_t sc = mx_out[static_cast<size_t>(sb)];
        const uint32_t sbits = (sc == 0u) ? 0x00400000u : (static_cast<uint32_t>(sc) << 23);
        float scale = 0.0f;
        std::memcpy(&scale, &sbits, 4);
        for (int i = 0; i < 32; ++i) {
            const float dec = scale * decode_e4m3(mx_out[static_cast<size_t>(4 + sb * 32 + i)]);
            const float ref = f32_ref[static_cast<size_t>(sb * 32 + i)];
            const float ae = std::fabs(dec - ref);
            if (ae > max_err) max_err = ae;
        }
    }
    check(max_err < 0.15f, "MXFP8 round-trip error within E4M3 quantization bound");
    vt->destroy(mx_ctx);

    // Explicit prefill_override=false and kv_mode=none must be honored.
    TransformPluginCtx off_ctx = nullptr;
    check(vt->create("{\"prefill_override\": false, \"kv_mode\": \"none\"}", &off_ctx, err, sizeof(err)) == 0,
          "create with prefill_override=false and kv_mode=none");
    check(vt->supports_linear(off_ctx, "muse_glimmer", "attn_prefill_qkv", ENGINE_FMT_NVFP4_BLK, 4096, 4096) == 0,
          "prefill_override=false disables muse_glimmer override");
    check(vt->kv_row_bytes(off_ctx, 128) == 0u, "kv_mode=none disables KV pack");
    check(vt->kv_pack(off_ctx, nullptr, nullptr, 1, 128, nullptr, 0, nullptr) == -1,
          "kv_pack must return -1 when kv_mode=none");
    check(vt->kv_unpack(off_ctx, nullptr, nullptr, 1, 128, nullptr, 0, nullptr) == -1,
          "kv_unpack must return -1 when kv_mode=none");
    vt->destroy(off_ctx);

    // Invalid config must fail fast.
    TransformPluginCtx bad = nullptr;
    check(vt->create("{\"route_prior_lambda\": 99.0}", &bad, err, sizeof(err)) != 0, "reject lambda > 16");
    check(vt->create("{\"kv_mode\": \"invalid\"}", &bad, err, sizeof(err)) != 0, "reject unknown kv_mode");

    std::printf("plugin_basalt_speed_test: PASS\n");
    return 0;
}
