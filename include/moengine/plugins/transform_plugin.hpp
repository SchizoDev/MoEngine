// include/moengine/plugins/transform_plugin.hpp - opt-in transform plugin C ABI v2
// (KV cache, logits, linear overrides, MoE routing, speculative verification).
//
// Default MoEngine serving is faithful (~0 KLD) and never loads a transform plugin automatically.
// Any opt-in transform lives behind this fixed-layout C ABI, declares its 3-tier classification
// (`Bit-exact repack`, `Speculative-only`, `Lossy / approximate`), and registers in `CommonOptions::lossy`
// when explicitly activated. Authored by Gemini (Antigravity).
#pragma once

#include "moengine/plugins/format_plugin.hpp"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MOENGINE_TRANSFORM_PLUGIN_ABI_VERSION 3

typedef void* TransformPluginCtx;

enum TransformKindFlags : uint32_t {
    TRANSFORM_KIND_NONE            = 0,
    TRANSFORM_KIND_KV_CACHE        = 1u << 0,  // Opt-in KV cache pack/unpack (`--kv-cache-dtype <name>`)
    TRANSFORM_KIND_LOGITS          = 1u << 1,  // Opt-in logit/sampling post-transform
    TRANSFORM_KIND_LINEAR_OVERRIDE = 1u << 2,  // Opt-in compute-bound dense linear override (probed at init)
    TRANSFORM_KIND_MOE_ROUTE       = 1u << 3,  // Opt-in MoE router score bias / post-topk residency hook
    TRANSFORM_KIND_SPEC_VERIFY     = 1u << 4,  // Opt-in host-side speculative verification rule
    TRANSFORM_KIND_WEIGHT_REPACK   = 1u << 5,  // Opt-in load-time weight repacking (CPU host-chunk converter)
};

enum TransformTier : uint32_t {
    TRANSFORM_TIER_BIT_EXACT_REPACK  = 1,  // Bit-exact repack
    TRANSFORM_TIER_SPECULATIVE_ONLY  = 2,  // Speculative-only
    TRANSFORM_TIER_LOSSY_APPROXIMATE = 3,  // Lossy / approximate
};

struct LinearMatOutDesc {
    const void* weight_ptr;
    uint32_t    weight_fmt;  // EngineQuantFmt
    int32_t     rows;
    int32_t     cols;
    float*      y_f32;
    int32_t     ld_y;
};

struct LinearOverrideDesc {
    const char*      arch;
    const char*      op_role;
    int32_t          layer;
    ActView          x;
    int32_t          n_tokens;
    uint32_t         pdl_flags;
    int32_t          n_mats;     // 1..3 (matches dense_linear / dense_linear2 / dense_linear3)
    LinearMatOutDesc mats[3];
};

struct MoERouteViewDev {
    float*             router_logits;
    const float*       router_bias;
    const void* const* d_expert_table;  // flat [n_moe * n_experts]: non-null = VRAM-resident, null = host-RAM miss
    int32_t            moe_idx;
    int32_t*           topk_ids;
    float*             topk_weights;
    int32_t            n_tokens;
    int32_t            n_experts;
    int32_t            top_k;
    float              routed_scale;
    int32_t            layer;
};

enum SpecVerifyFlags : uint32_t {
    SPEC_VERIFY_NONE       = 0,
    SPEC_VERIFY_GREEDY     = 1u << 0,
    SPEC_VERIFY_GRAMMAR    = 1u << 1,
    SPEC_VERIFY_LOGIT_BIAS = 1u << 2,
};

struct SpecVerifyHostDesc {
    const float* target_prob_of_draft;  // optional, nullptr if not gathered
    int32_t      draft_token;
    float        temperature;
    uint32_t     flags;                 // SpecVerifyFlags
};

struct WeightRepackQuery {
    const char* arch;         // model architecture id
    const char* tensor_name;  // checkpoint tensor name, e.g., "output.weight"
    uint32_t    src_fmt;      // EngineQuantFmt of the checkpoint tensor (e.g., ENGINE_FMT_BF16)
    int32_t     rows;
    int32_t     cols;
};

struct TransformPluginVTable {
    const char* name;            // e.g., "basalt_speed", "kv_q4_demo"
    const char* effect_summary;  // Human-readable accuracy impact recorded in CommonOptions::lossy & INFO effect_summary=
    uint32_t    abi_version;     // MOENGINE_TRANSFORM_PLUGIN_ABI_VERSION (2)
    uint32_t    kind_flags;      // Bitmask of TransformKindFlags (must be non-zero)

    // 1. Lifecycle (MANDATORY)
    int  (*create)(const char* config_json, TransformPluginCtx* out_ctx, char* err, size_t err_len);
    void (*destroy)(TransformPluginCtx ctx);

    // 2. Graph-Safety & Workspace Hooks (MANDATORY)
    size_t   (*workspace_bytes)(TransformPluginCtx ctx, int32_t max_tokens);
    int      (*warmup)(TransformPluginCtx ctx, cudaStream_t stream);
    uint64_t (*state_epoch)(TransformPluginCtx ctx);

    // 3. KV Cache Transform Hooks (MANDATORY when kind_flags & TRANSFORM_KIND_KV_CACHE)
    size_t (*kv_row_bytes)(TransformPluginCtx ctx, int32_t head_dim);
    int    (*kv_pack)(TransformPluginCtx ctx, const void* src_bf16, void* dst_packed,
                      int32_t n_rows, int32_t head_dim, void* workspace, size_t workspace_sz,
                      cudaStream_t stream);
    int    (*kv_unpack)(TransformPluginCtx ctx, const void* src_packed, void* dst_bf16,
                        int32_t n_rows, int32_t head_dim, void* workspace, size_t workspace_sz,
                        cudaStream_t stream);

    // 4. Logit Transform Hook (MANDATORY when kind_flags & TRANSFORM_KIND_LOGITS)
    int (*transform_logits)(TransformPluginCtx ctx, float* logits, int32_t vocab_size, int32_t n_rows,
                            void* workspace, size_t workspace_sz, cudaStream_t stream);

    // 5. v2 Fields & Hooks
    uint32_t tier;  // TransformTier (1=Bit-exact repack, 2=Speculative-only, 3=Lossy / approximate)

    // Linear override (MANDATORY when kind_flags & TRANSFORM_KIND_LINEAR_OVERRIDE)
    // `supports_linear` is probed once at session init outside CUDA graph capture.
    int (*supports_linear)(TransformPluginCtx ctx, const char* arch, const char* op_role,
                           uint32_t weight_fmt, int32_t rows, int32_t cols);
    int (*linear_override)(TransformPluginCtx ctx, const LinearOverrideDesc* desc,
                           void* workspace, size_t workspace_sz, cudaStream_t stream);

    // MoE routing hooks (at least one MANDATORY when kind_flags & TRANSFORM_KIND_MOE_ROUTE)
    int (*moe_route_score_bias)(TransformPluginCtx ctx, const MoERouteViewDev* view,
                                void* workspace, size_t workspace_sz, cudaStream_t stream);
    int (*moe_route_post_topk)(TransformPluginCtx ctx, const MoERouteViewDev* view,
                               void* workspace, size_t workspace_sz, cudaStream_t stream);

    // Host-side speculative verify hook (MANDATORY when kind_flags & TRANSFORM_KIND_SPEC_VERIFY)
    // Returns 1 to accept draft token, 0 to fall back to standard rejection sampling.
    int (*spec_verify_accept_host)(TransformPluginCtx ctx, const SpecVerifyHostDesc* desc);

    // 6. v3 Load-Time Weight Repack Hooks (MANDATORY when kind_flags & TRANSFORM_KIND_WEIGHT_REPACK)
    // `supports_weight_repack` returns 1 if the plugin wants to repack this tensor at load time,
    // populating destination format, total destination bytes, and chunk input/output granularities.
    // `repack_weight_chunk` must be thread-safe (invoked concurrently across loader worker threads)
    // and returns 0 on success, non-zero on error.
    int (*supports_weight_repack)(TransformPluginCtx ctx, const WeightRepackQuery* query,
                                  uint32_t* out_dst_fmt, uint64_t* out_dst_bytes,
                                  uint64_t* out_src_chunk_bytes, uint64_t* out_dst_chunk_bytes);
    int (*repack_weight_chunk)(TransformPluginCtx ctx, const WeightRepackQuery* query,
                               const void* src_host, uint64_t src_bytes,
                               void* dst_host, uint64_t dst_bytes,
                               char* err, size_t err_len);
};

#ifdef __cplusplus
}
#endif
