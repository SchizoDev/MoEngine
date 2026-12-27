// include/moengine/plugins/format_plugin.hpp - the CUDA-graph-safe format plugin ABI.
//
// A plugin is a container reader and/or a Tier-2 execution backend for a model format that is not part of the
// native Tier-1 fast path.  The ABI is fixed-layout C so the same header compiles in CUDA and host-only translation
// units.
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(__CUDACC__) || defined(MOENGINE_HAS_CUDA)
#include <cuda_runtime_api.h>
#elif defined(__CUDA_RUNTIME_H__) || defined(__CUDA_RUNTIME_API_H__)
#include <cuda_runtime_api.h>
#else
// Host-only translation units need only the opaque handle type declared by the CUDA runtime headers.
typedef struct CUstream_st* cudaStream_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MOENGINE_FORMAT_PLUGIN_ABI_VERSION 2

typedef struct PluginRepoOpaque* PluginRepoHandle;

enum EngineQuantFmt : uint32_t {
    ENGINE_FMT_OPAQUE       = 0,  // Plugin-private format; must execute via plugin vtable
    ENGINE_FMT_F32          = 1,
    ENGINE_FMT_BF16         = 30,
    ENGINE_FMT_Q8_0         = 8,
    ENGINE_FMT_NVFP4_BLK    = 40,
    ENGINE_FMT_F8_E4M3      = 44,
    ENGINE_FMT_NVFP4_PLANES = 45,
    ENGINE_FMT_MXFP8        = 46,
};

enum ActDtype : uint32_t {
    ACT_F32  = 0,
    ACT_BF16 = 1,
    ACT_Q8_1 = 2,
};

enum LinearEpilogue : uint32_t {
    EPILOGUE_STORE   = 0,
    EPILOGUE_ADD_F32 = 1,
    EPILOGUE_SWIGLU  = 2,
    EPILOGUE_GEGLU   = 3,
};

enum PdlFlags : uint32_t {
    PDL_NONE        = 0,
    PDL_WAIT_PREV   = 1u << 0,  // Kernel must pdl_wait() before reading activations
    PDL_LAUNCH_NEXT = 1u << 1,  // Kernel must pdl_launch_dependents() before epilogue finishes
};

struct ActView {
    void*    ptr;    // Device pointer
    uint32_t dtype;  // ActDtype
    int32_t  ld;     // Leading dimension in elements (or bytes for Q8_1)
};

struct WeightSlabDesc {
    uint64_t byte_size;      // Payload bytes
    uint32_t alignment;      // e.g., 256B GPU, 4096B O_DIRECT (0: the engine's default 256B)
    uint32_t guard_bytes;    // Zeroed over-read guard (e.g., kReadPast / 64 KiB)
    uint32_t engine_fmt;     // EngineQuantFmt (if != OPAQUE, Core may run native fast path)
    uint32_t n_planes;       // 1 for contiguous/packed blob; 2-3 for split code/scale/offset
    uint64_t plane_off[3];   // Relative byte offsets within slab
};

// Device-resident MoE plan updated between windows without re-capturing CUDA graphs
struct MoEPlanDev {
    const int32_t*  topk_ids;        // [n_tokens * top_k]
    const float*    topk_weights;    // [n_tokens * top_k]
    const uint64_t* dev_expert_ptrs; // Fixed device table patched by ExpertTier::place()
    int32_t         n_tokens;
    int32_t         top_k;
    int32_t         layer;
};

// A named byte range of a container format (a model pack's section table).  `offset` is absolute in the
// plugin's file; `bytes` is the section's payload length.
typedef struct PluginSectionInfo {
    char     name[128];      // NUL-padded section name
    uint64_t offset;
    uint64_t bytes;
} PluginSectionInfo;

typedef struct PluginContainerInfo {
    uint64_t file_bytes;
    uint32_t section_count;
    uint32_t reserved;
} PluginContainerInfo;

struct FormatPluginVTable {
    const char* name;         // "gguf", "moengine", "exl3", "strata"
    uint32_t    abi_version;  // MOENGINE_FORMAT_PLUGIN_ABI_VERSION

    // 1. Lifecycle & Discovery
    int  (*probe)(const char* path);
    int  (*open)(const char* path, const char* swizzle_cache_dir,
                 PluginRepoHandle* out_repo, char* err, size_t err_len);
    void (*close)(PluginRepoHandle repo);

    // 2. Graph-Safety & Memory Budget Hooks (MANDATORY)
    size_t   (*workspace_bytes)(PluginRepoHandle repo, int32_t max_tokens);
    int      (*warmup)(PluginRepoHandle repo, cudaStream_t stream); // Call before cudaStreamBeginCapture
    uint64_t (*state_epoch)(PluginRepoHandle repo);                 // Increments on any internal ptr change

    // 3. Weight Slab Description & Streaming Ingestion (supports SLEEP/WAKE reload)
    int (*describe_tensor)(PluginRepoHandle repo, const char* name, WeightSlabDesc* out_desc);
    int (*describe_expert)(PluginRepoHandle repo, int32_t layer, WeightSlabDesc* out_desc);
    int (*read_tensor)(PluginRepoHandle repo, const char* name,
                       void* dst_host, size_t bytes, char* err, size_t err_len);
    int (*read_expert)(PluginRepoHandle repo, int32_t layer, int32_t expert,
                       void* dst_host, size_t bytes, char* err, size_t err_len);

    // 4. Optional Tier-2 Execution (NULL if ingestion-only plugin producing native EngineQuantFmt)
    int (*linear_group)(PluginRepoHandle repo,
                        const void* const* weight_ptrs, int32_t n_mats, // 1..3 (e.g., Q+K+V, gate+up)
                        const ActView* in_act, ActView* out_act,
                        int32_t n_tokens, uint32_t epilogue,
                        void* workspace, size_t workspace_sz,
                        uint32_t pdl_flags, cudaStream_t stream);

    int (*moe_gpu)(PluginRepoHandle repo,
                   const MoEPlanDev* dev_plan,
                   const ActView* in_act, ActView* out_act,
                   void* workspace, size_t workspace_sz,
                   uint32_t pdl_flags, cudaStream_t stream);

    // 5. Optional Tier-2 CPU Expert Execution (decouples ExpertTier from NativeFmt)
    size_t (*cpu_act_stride)(PluginRepoHandle repo, int32_t layer);
    void   (*cpu_quant_act)(PluginRepoHandle repo, int32_t layer,
                            const float* in_f32, void* act_scratch);
    void   (*moe_cpu)(PluginRepoHandle repo, int32_t layer,
                      const void* act_scratch, const uint8_t* const* host_blobs,
                      const float* weights, int32_t n_experts, float* out_f32);

    // 6. Optional Container Section Table (formats that are a container of named byte ranges, e.g. a model pack).
    //    Fills out_info with file_bytes and section_count; when out_sections is non-null, fills up to capacity entries.
    //    Call with out_sections == NULL (or capacity 0) to query the count, then again with a sized buffer.
    //    Returns 0 on success, non-zero with err set on failure. NULL for non-container formats.
    int (*describe_container)(PluginRepoHandle repo, PluginContainerInfo* out_info,
                              PluginSectionInfo* out_sections, uint32_t capacity,
                              char* err, size_t err_len);

    // 7. Optional Dense-Model Slab Binding & Metadata Discovery (ABI v2; NULL if unused).
    //    `bind_tensor` associates a tensor name with its fixed device pointer (e.g., VmmSlab VA) and logical
    //    matrix shape `(rows, cols)` so `linear_group` can resolve per-projection format/shape metadata in O(1)
    //    on the host without device reads (100% CUDA-graph safe).
    //    `read_metadata` queries named metadata values (e.g., "general.architecture", "moengine.config_json",
    //    "moengine.effect_summary", "moengine.tokenizer.*") using a two-call size query (`dst == NULL` sets
    //    `*in_out_bytes` to the required byte count; `dst != NULL` writes up to `*in_out_bytes` bytes).
    int (*bind_tensor)(PluginRepoHandle repo, const char* name, const void* dev_ptr,
                       int64_t rows, int64_t cols, char* err, size_t err_len);
    int (*read_metadata)(PluginRepoHandle repo, const char* key,
                         void* dst, size_t* in_out_bytes, char* err, size_t err_len);
};

#ifdef __cplusplus
}
#endif
