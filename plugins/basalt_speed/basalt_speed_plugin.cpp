// plugins/basalt_speed/basalt_speed_plugin.cpp - TransformPluginVTable v2 implementation for basalt_speed.
// Implements all 4 roofline-verified priorities:
//   1. MoE residency (route_prior + route_tail_skip)
//   2. Speculative verification (relaxed_drafting)
//   3. Compute-bound prefill overrides (Glimmer 1.5 W4A4, Inkling 2 1-term FP4; explicitly off for NemoChonk decode)
//   4. Optional lossy KV cache packs (k8v5, k8v4, Hadamard nvfp4)
// Authored by Gemini (Antigravity).
#include "kernels/basalt_speed_kernels.cuh"
#include "moengine/plugins/transform_plugin.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

using moengine::plugins::basalt_speed::KvPackMode;

struct BasaltSpeedCtx {
    float route_prior_lambda = 1.5f;     // (0, 16]; 0 disables route_prior
    int32_t route_tail_skip_rank = 0;    // 1..top_k-1; 0 disables tail skip
    float relaxed_drafting_p = 0.5f;     // (0, 1]; 0 disables relaxed drafting
    bool prefill_override = true;        // Priority 3: Glimmer 1.5 / Inkling 2 compute-bound prefill (T > 16)
    KvPackMode kv_mode = KvPackMode::K8V5;
    uint64_t epoch = 1;
};

void write_err(char* err, size_t err_len, const char* msg) {
    if (err != nullptr && err_len > 0) {
        std::snprintf(err, err_len, "%s", msg ? msg : "error");
    }
}

bool extract_json_number(const std::string& js, const char* key, double& out) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = js.find(needle);
    if (p == std::string::npos) return false;
    p = js.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < js.size() && (js[p] == ' ' || js[p] == '\t' || js[p] == '\n' || js[p] == '\r')) ++p;
    char* end = nullptr;
    const double v = std::strtod(js.c_str() + p, &end);
    if (end == js.c_str() + p || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool extract_json_string(const std::string& js, const char* key, std::string& out) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = js.find(needle);
    if (p == std::string::npos) return false;
    p = js.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    p = js.find('"', p + 1);
    if (p == std::string::npos) return false;
    size_t q = js.find('"', p + 1);
    if (q == std::string::npos) return false;
    out = js.substr(p + 1, q - p - 1);
    return true;
}

int bs_create(const char* config_json, TransformPluginCtx* out_ctx, char* err, size_t err_len) {
    if (out_ctx == nullptr) {
        write_err(err, err_len, "basalt_speed: null out_ctx");
        return -1;
    }
    auto* ctx = new BasaltSpeedCtx();
    const std::string js = config_json ? config_json : "{}";
    double dv = 0.0;
    if (extract_json_number(js, "route_prior_lambda", dv)) {
        if (dv < 0.0 || dv > 16.0) {
            delete ctx;
            write_err(err, err_len, "basalt_speed: route_prior_lambda must be in [0, 16]");
            return -1;
        }
        ctx->route_prior_lambda = static_cast<float>(dv);
    }
    if (extract_json_number(js, "route_tail_skip_rank", dv)) {
        if (dv < 0.0 || dv > 64.0) {
            delete ctx;
            write_err(err, err_len, "basalt_speed: route_tail_skip_rank out of range");
            return -1;
        }
        ctx->route_tail_skip_rank = static_cast<int32_t>(dv);
    }
    if (extract_json_number(js, "relaxed_drafting_p", dv)) {
        if (dv < 0.0 || dv > 1.0) {
            delete ctx;
            write_err(err, err_len, "basalt_speed: relaxed_drafting_p must be in [0, 1]");
            return -1;
        }
        ctx->relaxed_drafting_p = static_cast<float>(dv);
    }
    std::string kv_s;
    if (extract_json_string(js, "kv_mode", kv_s)) {
        if (kv_s == "k8v5") ctx->kv_mode = KvPackMode::K8V5;
        else if (kv_s == "k8v4") ctx->kv_mode = KvPackMode::K8V4;
        else if (kv_s == "nvfp4") ctx->kv_mode = KvPackMode::NvFp4Hadamard;
        else {
            delete ctx;
            write_err(err, err_len, "basalt_speed: kv_mode must be k8v5, k8v4, or nvfp4");
            return -1;
        }
    }
    *out_ctx = ctx;
    return 0;
}

void bs_destroy(TransformPluginCtx raw) {
    delete static_cast<BasaltSpeedCtx*>(raw);
}

size_t bs_workspace_bytes(TransformPluginCtx /*ctx*/, int32_t /*max_tokens*/) {
    return 0;
}

int bs_warmup(TransformPluginCtx /*ctx*/, cudaStream_t /*stream*/) {
    return 0;
}

uint64_t bs_state_epoch(TransformPluginCtx raw) {
    const auto* ctx = static_cast<const BasaltSpeedCtx*>(raw);
    return ctx ? ctx->epoch : 0;
}

size_t bs_kv_row_bytes(TransformPluginCtx raw, int32_t head_dim) {
    const auto* ctx = static_cast<const BasaltSpeedCtx*>(raw);
    if (head_dim <= 0 || (head_dim % 16) != 0) return 0;
    const size_t n_groups = static_cast<size_t>(head_dim / 16);
    if (ctx && ctx->kv_mode == KvPackMode::NvFp4Hadamard) {
        return n_groups * 10u;  // 2B BF16 scale + 8B packed FP4
    }
    return n_groups * 18u;  // 2B BF16 scale + 16B quantized values
}

int bs_kv_pack(TransformPluginCtx raw, const void* src_bf16, void* dst_packed,
               int32_t n_rows, int32_t head_dim, void* /*workspace*/, size_t /*workspace_sz*/,
               cudaStream_t stream) {
    const auto* ctx = static_cast<const BasaltSpeedCtx*>(raw);
    if (!ctx) return -1;
#if defined(MOENGINE_BASALT_SPEED_HAS_CUDA)
    return moengine::plugins::basalt_speed::launch_kv_pack(src_bf16, dst_packed, n_rows, head_dim, ctx->kv_mode, stream);
#else
    (void) src_bf16; (void) dst_packed; (void) n_rows; (void) head_dim; (void) stream;
    return -1;
#endif
}

int bs_kv_unpack(TransformPluginCtx raw, const void* src_packed, void* dst_bf16,
                 int32_t n_rows, int32_t head_dim, void* /*workspace*/, size_t /*workspace_sz*/,
                 cudaStream_t stream) {
    const auto* ctx = static_cast<const BasaltSpeedCtx*>(raw);
    if (!ctx) return -1;
#if defined(MOENGINE_BASALT_SPEED_HAS_CUDA)
    return moengine::plugins::basalt_speed::launch_kv_unpack(src_packed, dst_bf16, n_rows, head_dim, ctx->kv_mode, stream);
#else
    (void) src_packed; (void) dst_bf16; (void) n_rows; (void) head_dim; (void) stream;
    return -1;
#endif
}

int bs_supports_linear(TransformPluginCtx raw, const char* arch, const char* op_role,
                       uint32_t weight_fmt, int32_t rows, int32_t cols) {
    const auto* ctx = static_cast<const BasaltSpeedCtx*>(raw);
    if (!ctx || !ctx->prefill_override || arch == nullptr || op_role == nullptr) return 0;
    if (rows <= 0 || cols <= 0 || (cols % 16) != 0) return 0;
    // Explicitly never override NemoChonk projections (decode is bandwidth-bound MXFP8/BF16).
    if (std::strcmp(arch, "nemochonk") == 0) return 0;
    if (std::strcmp(arch, "muse_glimmer") == 0 &&
        (weight_fmt == static_cast<uint32_t>(ENGINE_FMT_NVFP4_BLK) || weight_fmt == static_cast<uint32_t>(ENGINE_FMT_NVFP4_PLANES)) &&
        std::strncmp(op_role, "attn_prefill", 12) == 0) {
        return 1;
    }
    if (std::strcmp(arch, "inkling2") == 0 &&
        (weight_fmt == static_cast<uint32_t>(ENGINE_FMT_NVFP4_BLK) || weight_fmt == static_cast<uint32_t>(ENGINE_FMT_NVFP4_PLANES)) &&
        std::strncmp(op_role, "prefill", 7) == 0) {
        return 1;
    }
    return 0;
}

int bs_linear_override(TransformPluginCtx raw, const LinearOverrideDesc* desc,
                       void* workspace, size_t workspace_sz, cudaStream_t stream) {
    if (raw == nullptr || desc == nullptr) return -1;
#if defined(MOENGINE_BASALT_SPEED_HAS_CUDA)
    return moengine::plugins::basalt_speed::launch_prefill_linear_override(*desc, workspace, workspace_sz, stream);
#else
    (void) workspace; (void) workspace_sz; (void) stream;
    return -1;
#endif
}

int bs_moe_route_score_bias(TransformPluginCtx raw, const MoERouteViewDev* view,
                            void* /*workspace*/, size_t /*workspace_sz*/, cudaStream_t stream) {
    const auto* ctx = static_cast<const BasaltSpeedCtx*>(raw);
    if (!ctx || !view || ctx->route_prior_lambda <= 0.0f) return 0;
#if defined(MOENGINE_BASALT_SPEED_HAS_CUDA)
    return moengine::plugins::basalt_speed::launch_moe_route_prior(*view, ctx->route_prior_lambda, stream);
#else
    (void) stream;
    return 0;
#endif
}

int bs_moe_route_post_topk(TransformPluginCtx raw, const MoERouteViewDev* view,
                           void* /*workspace*/, size_t /*workspace_sz*/, cudaStream_t stream) {
    const auto* ctx = static_cast<const BasaltSpeedCtx*>(raw);
    if (!ctx || !view || ctx->route_tail_skip_rank <= 0) return 0;
#if defined(MOENGINE_BASALT_SPEED_HAS_CUDA)
    return moengine::plugins::basalt_speed::launch_moe_route_tail_skip(*view, ctx->route_tail_skip_rank, stream);
#else
    (void) stream;
    return 0;
#endif
}

int bs_spec_verify_accept_host(TransformPluginCtx raw, const SpecVerifyHostDesc* desc) {
    const auto* ctx = static_cast<const BasaltSpeedCtx*>(raw);
    if (!ctx || !desc || ctx->relaxed_drafting_p <= 0.0f) return 0;
    // Bypass on greedy, grammar/JSON, or logit_bias; active only under sampling (temp > 0).
    if (desc->temperature <= 0.0f) return 0;
    if ((desc->flags & (SPEC_VERIFY_GREEDY | SPEC_VERIFY_GRAMMAR | SPEC_VERIFY_LOGIT_BIAS)) != 0u) return 0;
    if (desc->target_prob_of_draft == nullptr) return 0;
    return (*desc->target_prob_of_draft >= ctx->relaxed_drafting_p) ? 1 : 0;
}

const TransformPluginVTable kBasaltSpeedVTable = {
    .name = "basalt_speed",
    .effect_summary = "Lossy / approximate: MoE route_prior/tail_skip residency bias, relaxed_drafting sampling verify, compute-bound prefill FP4 overrides, and optional k8v5/k8v4/nvfp4 KV packs",
    .abi_version = MOENGINE_TRANSFORM_PLUGIN_ABI_VERSION,
    .kind_flags = TRANSFORM_KIND_KV_CACHE | TRANSFORM_KIND_LINEAR_OVERRIDE | TRANSFORM_KIND_MOE_ROUTE | TRANSFORM_KIND_SPEC_VERIFY,
    .create = bs_create,
    .destroy = bs_destroy,
    .workspace_bytes = bs_workspace_bytes,
    .warmup = bs_warmup,
    .state_epoch = bs_state_epoch,
    .kv_row_bytes = bs_kv_row_bytes,
    .kv_pack = bs_kv_pack,
    .kv_unpack = bs_kv_unpack,
    .transform_logits = nullptr,
    .tier = TRANSFORM_TIER_LOSSY_APPROXIMATE,
    .supports_linear = bs_supports_linear,
    .linear_override = bs_linear_override,
    .moe_route_score_bias = bs_moe_route_score_bias,
    .moe_route_post_topk = bs_moe_route_post_topk,
    .spec_verify_accept_host = bs_spec_verify_accept_host,
};

}  // namespace

extern "C" const TransformPluginVTable* moengine_transform_plugin_basalt_speed(void) {
    return &kBasaltSpeedVTable;
}

extern "C" const TransformPluginVTable* moengine_transform_plugin_entry(void) {
    return &kBasaltSpeedVTable;
}
