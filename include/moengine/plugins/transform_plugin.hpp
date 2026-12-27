// include/moengine/plugins/transform_plugin.hpp - opt-in lossy transform plugin C ABI (KV cache / logits).
//
// Default MoEngine serving is faithful (~0 KLD) and never loads a transform plugin automatically.
// Any lossy or accuracy-trading KV quantization or logit transform lives in an opt-in plugin behind this fixed-layout
// C ABI and registers its warning in `CommonOptions::lossy` when active.
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(__CUDACC__) || defined(MOENGINE_HAS_CUDA)
#include <cuda_runtime_api.h>
#elif defined(__CUDA_RUNTIME_H__) || defined(__CUDA_RUNTIME_API_H__)
#include <cuda_runtime_api.h>
#else
typedef struct CUstream_st* cudaStream_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MOENGINE_TRANSFORM_PLUGIN_ABI_VERSION 1

typedef void* TransformPluginCtx;

enum TransformKindFlags : uint32_t {
    TRANSFORM_KIND_NONE     = 0,
    TRANSFORM_KIND_KV_CACHE = 1u << 0,  // Opt-in lossy KV cache pack/unpack (`--kv-cache-dtype <name>`)
    TRANSFORM_KIND_LOGITS   = 1u << 1,  // Opt-in lossy logit/sampling post-transform
};

struct TransformPluginVTable {
    const char* name;            // e.g., "kv_q4_demo" (matched by --kv-cache-dtype <name>)
    const char* effect_summary;  // Human-readable accuracy impact recorded in CommonOptions::lossy
    uint32_t    abi_version;     // MOENGINE_TRANSFORM_PLUGIN_ABI_VERSION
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
};

#ifdef __cplusplus
}
#endif
