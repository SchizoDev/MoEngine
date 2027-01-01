// plugins/basalt_speed/basalt_speed_plugin.cpp - TransformPluginVTable v2 implementation for basalt_speed.
// Implements all 4 roofline-verified priorities:
//   1. MoE residency (route_prior + route_tail_skip)
//   2. Speculative verification (relaxed_drafting)
//   3. Compute-bound prefill overrides (Glimmer 1.5 W4A4, Inkling 2 1-term FP4; explicitly off for NemoChonk decode)
//   4. Optional lossy KV cache packs (k8v5, k8v4, Hadamard nvfp4)
// Authored by Gemini (Antigravity).
#include "kernels/basalt_speed_kernels.cuh"
#include "moengine/plugins/transform_plugin.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

using moengine::plugins::basalt_speed::KvPackMode;

struct BasaltSpeedCtx {
    // Pillar 3 & Pillar 6: every lossy optimization defaults OFF and must be opted into explicitly via JSON config.
    float route_prior_lambda = 0.0f;     // (0, 16]; 0 disables route_prior
    int32_t route_tail_skip_rank = 0;    // 1..top_k-1; 0 disables tail skip
    float relaxed_drafting_p = 0.0f;     // (0, 1]; 0 disables relaxed drafting
    bool prefill_override = false;       // Priority 3: Glimmer 1.5 / Inkling 2 compute-bound prefill (T > 16)
    bool dense_mxfp8 = false;            // Priority 5: load-time BF16 -> MXFP8 repack for unscaled dense & head weights
    KvPackMode kv_mode = KvPackMode::None;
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

bool extract_json_bool(const std::string& js, const char* key, bool& out) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = js.find(needle);
    if (p == std::string::npos) return false;
    p = js.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < js.size() && (js[p] == ' ' || js[p] == '\t' || js[p] == '\n' || js[p] == '\r')) ++p;
    if (js.compare(p, 4, "true") == 0) {
        out = true;
        return true;
    }
    if (js.compare(p, 5, "false") == 0) {
        out = false;
        return true;
    }
    return false;
}

bool ends_with(const char* s, const char* suffix) {
    if (s == nullptr || suffix == nullptr) return false;
    const size_t sl = std::strlen(s);
    const size_t xl = std::strlen(suffix);
    return sl >= xl && std::memcmp(s + sl - xl, suffix, xl) == 0;
}

// Exact IEEE FP32 -> E4M3 (FN, satfinite, round-to-nearest-even), matching Blackwell MXFP8 blocks.
uint8_t encode_e4m3_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u == 0u) return sign;
    if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);  // clamp to +-448.0
    const int exp_f32 = static_cast<int>((abs_u >> 23) & 0xFFu) - 127;
    const uint32_t mant_f32 = abs_u & 0x7FFFFFu;
    int e4 = exp_f32 + 7;
    if (e4 > 0) {
        const uint32_t rem = mant_f32 & 0xFFFFFu;
        uint32_t m3 = mant_f32 >> 20;
        if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
            ++m3;
            if (m3 == 8u) {
                m3 = 0u;
                ++e4;
            }
        }
        if (e4 > 15 || (e4 == 15 && m3 > 6u)) return static_cast<uint8_t>(sign | 0x7Eu);
        return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | m3);
    }
    const int shift = 21 - e4;
    if (shift >= 25) return sign;
    const uint32_t full = 0x800000u | mant_f32;
    const uint32_t half = 1u << (shift - 1);
    const uint32_t mask = (1u << shift) - 1u;
    uint32_t m3 = full >> shift;
    const uint32_t rem = full & mask;
    if (rem > half || (rem == half && (m3 & 1u))) ++m3;
    if (m3 >= 8u) return static_cast<uint8_t>(sign | (1u << 3));
    return static_cast<uint8_t>(sign | m3);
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
    bool bv = false;
    if (extract_json_bool(js, "prefill_override", bv)) {
        ctx->prefill_override = bv;
    }
    if (extract_json_bool(js, "dense_mxfp8", bv)) {
        ctx->dense_mxfp8 = bv;
    }
    std::string kv_s;
    if (extract_json_string(js, "kv_mode", kv_s)) {
        if (kv_s == "none") ctx->kv_mode = KvPackMode::None;
        else if (kv_s == "k8v5") ctx->kv_mode = KvPackMode::K8V5;
        else if (kv_s == "k8v4") ctx->kv_mode = KvPackMode::K8V4;
        else if (kv_s == "nvfp4") ctx->kv_mode = KvPackMode::NvFp4Hadamard;
        else {
            delete ctx;
            write_err(err, err_len, "basalt_speed: kv_mode must be none, k8v5, k8v4, or nvfp4");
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
    if (!ctx || ctx->kv_mode == KvPackMode::None) return 0;
    if (head_dim <= 0 || (head_dim % 16) != 0) return 0;
    const size_t n_groups = static_cast<size_t>(head_dim / 16);
    if (ctx->kv_mode == KvPackMode::NvFp4Hadamard) {
        return n_groups * 10u;  // 2B BF16 scale + 8B packed FP4
    }
    return n_groups * 18u;  // 2B BF16 scale + 16B quantized values
}

int bs_kv_pack(TransformPluginCtx raw, const void* src_bf16, void* dst_packed,
               int32_t n_rows, int32_t head_dim, void* /*workspace*/, size_t /*workspace_sz*/,
               cudaStream_t stream) {
    const auto* ctx = static_cast<const BasaltSpeedCtx*>(raw);
    if (!ctx || ctx->kv_mode == KvPackMode::None) return -1;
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
    if (!ctx || ctx->kv_mode == KvPackMode::None) return -1;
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

int bs_supports_weight_repack(TransformPluginCtx raw, const WeightRepackQuery* query,
                              uint32_t* out_dst_fmt, uint64_t* out_dst_bytes,
                              uint64_t* out_src_chunk_bytes, uint64_t* out_dst_chunk_bytes) {
    const auto* ctx = static_cast<const BasaltSpeedCtx*>(raw);
    if (!ctx || !ctx->dense_mxfp8 || query == nullptr || query->arch == nullptr || query->tensor_name == nullptr) {
        return 0;
    }
    if (std::strcmp(query->arch, "nemochonk") != 0) return 0;
    if (query->src_fmt != static_cast<uint32_t>(ENGINE_FMT_BF16)) return 0;
    if (query->rows <= 0 || query->cols <= 0 || (query->rows % 128) != 0 || (query->cols % 128) != 0) return 0;
    // Match upstream Mistral-5-Nano-Preview-MXFP4.basalt: repack DeltaProduct projections, MoE latent
    // down/up projections, & untied output head to MXFP8 (block-32 UE8M0 power-of-two scales, one
    // rounding from BF16), keeping routers, decay/beta, indexer keys, embeddings, and vision in BF16.
    const char* tn = query->tensor_name;
    const bool match = std::strcmp(tn, "output.weight") == 0 ||
                       ends_with(tn, "attention.wq.weight") ||
                       ends_with(tn, "attention.wk.weight") ||
                       ends_with(tn, "attention.wv.weight") ||
                       ends_with(tn, "attention.wo_gate.weight") ||
                       ends_with(tn, "attention.wo.weight") ||
                       ends_with(tn, "routed_expert_down_proj.weight") ||
                       ends_with(tn, "routed_expert_up_proj.weight");
    if (!match) return 0;
    if (out_dst_fmt) *out_dst_fmt = static_cast<uint32_t>(ENGINE_FMT_MXFP8);
    if (out_dst_bytes) {
        *out_dst_bytes = static_cast<uint64_t>(query->rows) * static_cast<uint64_t>(query->cols / 128) * 132ull;
    }
    if (out_src_chunk_bytes) *out_src_chunk_bytes = 256ull;  // 128 BF16 values
    if (out_dst_chunk_bytes) *out_dst_chunk_bytes = 132ull;  // 4 UE8M0 scales + 128 E4M3 codes
    return 1;
}

int bs_repack_weight_chunk(TransformPluginCtx raw, const WeightRepackQuery* query,
                           const void* src_host, uint64_t src_bytes,
                           void* dst_host, uint64_t dst_bytes,
                           char* err, size_t err_len) {
    const auto* ctx = static_cast<const BasaltSpeedCtx*>(raw);
    if (!ctx || !ctx->dense_mxfp8 || query == nullptr || src_host == nullptr || dst_host == nullptr) {
        write_err(err, err_len, "basalt_speed: invalid weight repack arguments");
        return -1;
    }
    if ((src_bytes % 256ull) != 0ull) {
        write_err(err, err_len, "basalt_speed: MXFP8 repack requires a multiple of 256 BF16 bytes (128 values)");
        return -1;
    }
    const uint64_t n_blocks = src_bytes / 256ull;
    if (dst_bytes < n_blocks * 132ull) {
        write_err(err, err_len, "basalt_speed: destination buffer too small for MXFP8 blocks");
        return -1;
    }
    const auto* src = static_cast<const uint8_t*>(src_host);
    auto* dst = static_cast<uint8_t*>(dst_host);
    uint16_t h[128];
    float xf[32];
    for (uint64_t b = 0; b < n_blocks; ++b) {
        std::memcpy(h, src + b * 256ull, 256ull);
        uint8_t* out = dst + b * 132ull;
        for (int sb = 0; sb < 4; ++sb) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const uint32_t u = static_cast<uint32_t>(h[sb * 32 + i]) << 16;
                float x = 0.0f;
                std::memcpy(&x, &u, sizeof(x));
                if (!std::isfinite(x)) {
                    write_err(err, err_len, "basalt_speed: non-finite BF16 weight in MXFP8 repack");
                    return -1;
                }
                xf[i] = x;
                const float ax = std::fabs(x);
                if (ax > amax) amax = ax;
            }
            uint8_t sb_u8 = 0u;
            float inv = 0.0f;
            if (amax > 0.0f) {
                const float ratio = amax * (1.0f / 448.0f);
                uint32_t rbits = 0;
                std::memcpy(&rbits, &ratio, sizeof(rbits));
                int e = static_cast<int>((rbits >> 23) & 0xFFu) - 127 + ((rbits & 0x7FFFFFu) != 0u ? 1 : 0);
                e = std::clamp(e, -127, 127);
                sb_u8 = static_cast<uint8_t>(e + 127);
                const uint32_t inv_bits = (e == 127) ? 0x00400000u : (static_cast<uint32_t>(127 - e) << 23);
                std::memcpy(&inv, &inv_bits, sizeof(inv));
            }
            out[sb] = sb_u8;
            for (int i = 0; i < 32; ++i) {
                const float w = std::clamp(xf[i] * inv, -448.0f, 448.0f);
                out[4 + sb * 32 + i] = encode_e4m3_rne(w);
            }
        }
    }
    return 0;
}

const TransformPluginVTable kBasaltSpeedVTable = {
    .name = "basalt_speed",
    .effect_summary = "Lossy / approximate: opt-in MXFP8 dense/head repack, MoE route_prior/tail_skip residency bias, relaxed_drafting sampling verify, compute-bound prefill FP4 overrides, and optional k8v5/k8v4/nvfp4 KV packs",
    .abi_version = MOENGINE_TRANSFORM_PLUGIN_ABI_VERSION,
    .kind_flags = TRANSFORM_KIND_KV_CACHE | TRANSFORM_KIND_LINEAR_OVERRIDE | TRANSFORM_KIND_MOE_ROUTE |
                  TRANSFORM_KIND_SPEC_VERIFY | TRANSFORM_KIND_WEIGHT_REPACK,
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
    .supports_weight_repack = bs_supports_weight_repack,
    .repack_weight_chunk = bs_repack_weight_chunk,
};

}  // namespace

extern "C" const TransformPluginVTable* moengine_transform_plugin_basalt_speed(void) {
    return &kBasaltSpeedVTable;
}

extern "C" const TransformPluginVTable* moengine_transform_plugin_entry(void) {
    return &kBasaltSpeedVTable;
}
