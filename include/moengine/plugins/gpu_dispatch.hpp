// include/moengine/plugins/gpu_dispatch.hpp - CUDA-graph-safe Tier-2 plugin GPU execution helper.
//
// Manages persistent device workspace sizing (`workspace_bytes`), pre-capture `warmup`, `state_epoch` graph
// invalidation tracking, and `linear_group` / `moe_gpu` dispatch for opaque format plugins (`ENGINE_FMT_OPAQUE`).
// Default Tier-1 direct `.safetensors` serving never constructs or calls this helper (0% overhead).
#pragma once

#include "moengine/plugins/format_plugin.hpp"
#include "moengine/plugins/transform_plugin.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace moengine::plugins {

class PluginGpuExecutor {
public:
    PluginGpuExecutor() = default;
    ~PluginGpuExecutor();

    PluginGpuExecutor(const PluginGpuExecutor&) = delete;
    PluginGpuExecutor& operator=(const PluginGpuExecutor&) = delete;

    /// Binds to `(vtable, repo)` and pre-allocates `vtable->workspace_bytes(repo, max_tokens)` on the current device.
    bool init(const FormatPluginVTable* vtable, PluginRepoHandle repo, int32_t max_tokens, std::string& err);
    void release();

    bool bound() const { return vtable_ != nullptr && repo_ != nullptr; }
    bool has_linear_group() const { return bound() && vtable_->linear_group != nullptr; }
    bool has_moe_gpu() const { return bound() && vtable_->moe_gpu != nullptr; }
    const FormatPluginVTable* vtable() const { return vtable_; }
    PluginRepoHandle repo() const { return repo_; }

    /// Associates `name` with its fixed device pointer and shape `(rows, cols)` when supported by the plugin.
    bool bind_tensor(const char* name, const void* dev_ptr, int64_t rows, int64_t cols, std::string& err) const;

    /// Queries a named plugin metadata string via `FormatPluginVTable::read_metadata`.
    bool read_metadata(const char* key, std::string& out, std::string& err) const;

    void* workspace() const { return workspace_; }
    size_t workspace_bytes() const { return workspace_bytes_; }

    /// Calls `vtable->warmup(repo, stream)` outside CUDA graph capture and records `state_epoch()`.
    bool warmup(cudaStream_t stream, std::string& err);

    /// Current plugin state epoch (0 when unbound).
    uint64_t state_epoch() const;

    /// True when the plugin's `state_epoch()` advanced since the last `acknowledge_epoch()` / `warmup()`.
    /// Callers must invalidate captured CUDA graphs whenever this returns true.
    bool epoch_changed() const;
    void acknowledge_epoch();

    /// Dispatches `FormatPluginVTable::linear_group` using the pre-allocated workspace and `pdl_flags`.
    int linear_group(const void* const* weight_ptrs, int32_t n_mats, const ActView& in_act, ActView& out_act,
                     int32_t n_tokens, uint32_t epilogue, uint32_t pdl_flags, cudaStream_t stream) const;

    /// Dispatches `FormatPluginVTable::moe_gpu` using the pre-allocated workspace and `pdl_flags`.
    int moe_gpu(const MoEPlanDev& dev_plan, const ActView& in_act, ActView& out_act, uint32_t pdl_flags,
                cudaStream_t stream) const;

private:
    const FormatPluginVTable* vtable_ = nullptr;
    PluginRepoHandle repo_ = nullptr;
    void* workspace_ = nullptr;
    size_t workspace_bytes_ = 0;
    uint64_t last_epoch_ = 0;
    mutable bool stream_used_ = false;
};

/// Queries a named metadata value from `(vtable, repo)` via `FormatPluginVTable::read_metadata`.
/// Returns false if the hook is null, the key is missing, or the read fails (setting `err`).
bool read_plugin_metadata(const FormatPluginVTable* vtable, PluginRepoHandle repo, const char* key,
                          std::string& out, std::string& err);

/// Binds a tensor name to its fixed device pointer and shape `(rows, cols)` on `(vtable, repo)`.
/// Returns true as a no-op when `vtable->bind_tensor` is null.
bool bind_plugin_tensor(const FormatPluginVTable* vtable, PluginRepoHandle repo, const char* name,
                        const void* dev_ptr, int64_t rows, int64_t cols, std::string& err);

/// Explicit stream slot tag for dual-stream execution (never compare cudaStream_t pointers).
enum class StreamSlot : int {
    Main = 0,
    Side = 1,
    Count = 2,
};

/// CUDA-graph-safe dual-stream executor for an active TransformPluginVTable v2 instance.
class TransformGpuExecutor {
public:
    TransformGpuExecutor() = default;
    ~TransformGpuExecutor();

    TransformGpuExecutor(const TransformGpuExecutor&) = delete;
    TransformGpuExecutor& operator=(const TransformGpuExecutor&) = delete;

    bool init(const TransformPluginVTable* vtable, const char* config_json, int32_t max_tokens, std::string& err);
    void release();

    bool bound() const { return vtable_ != nullptr && ctx_ != nullptr; }
    const TransformPluginVTable* vtable() const { return vtable_; }
    TransformPluginCtx ctx() const { return ctx_; }

    bool has_linear_override() const {
        return bound() && (vtable_->kind_flags & TRANSFORM_KIND_LINEAR_OVERRIDE) != 0u &&
               vtable_->supports_linear != nullptr && vtable_->linear_override != nullptr;
    }
    bool has_moe_route_score_bias() const {
        return bound() && (vtable_->kind_flags & TRANSFORM_KIND_MOE_ROUTE) != 0u &&
               vtable_->moe_route_score_bias != nullptr;
    }
    bool has_moe_route_post_topk() const {
        return bound() && (vtable_->kind_flags & TRANSFORM_KIND_MOE_ROUTE) != 0u &&
               vtable_->moe_route_post_topk != nullptr;
    }
    bool has_spec_verify() const {
        return bound() && (vtable_->kind_flags & TRANSFORM_KIND_SPEC_VERIFY) != 0u &&
               vtable_->spec_verify_accept_host != nullptr;
    }
    bool has_weight_repack() const {
        return bound() && (vtable_->kind_flags & TRANSFORM_KIND_WEIGHT_REPACK) != 0u &&
               vtable_->supports_weight_repack != nullptr && vtable_->repack_weight_chunk != nullptr;
    }

    bool warmup(cudaStream_t stream, std::string& err);
    uint64_t state_epoch() const;
    bool epoch_changed() const;
    void acknowledge_epoch();

    bool supports_linear(const char* arch, const char* op_role, uint32_t weight_fmt, int32_t rows, int32_t cols) const;
    int linear_override(const LinearOverrideDesc& desc, StreamSlot slot, cudaStream_t stream) const;
    int moe_route_score_bias(const MoERouteViewDev& view, StreamSlot slot, cudaStream_t stream) const;
    int moe_route_post_topk(const MoERouteViewDev& view, StreamSlot slot, cudaStream_t stream) const;
    int spec_verify_accept_host(const SpecVerifyHostDesc& desc) const;
    bool supports_weight_repack(const WeightRepackQuery& query, uint32_t& out_dst_fmt, uint64_t& out_dst_bytes,
                                uint64_t& out_src_chunk_bytes, uint64_t& out_dst_chunk_bytes) const;
    int repack_weight_chunk(const WeightRepackQuery& query, const void* src_host, uint64_t src_bytes,
                            void* dst_host, uint64_t dst_bytes, std::string& err) const;

private:
    const TransformPluginVTable* vtable_ = nullptr;
    TransformPluginCtx ctx_ = nullptr;
    void* workspace_[static_cast<int>(StreamSlot::Count)] = {nullptr, nullptr};
    size_t workspace_bytes_ = 0;
    uint64_t last_epoch_ = 0;
    mutable bool stream_used_ = false;
};

}  // namespace moengine::plugins
