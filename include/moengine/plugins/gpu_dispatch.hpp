// include/moengine/plugins/gpu_dispatch.hpp - CUDA-graph-safe Tier-2 plugin GPU execution helper.
//
// Manages persistent device workspace sizing (`workspace_bytes`), pre-capture `warmup`, `state_epoch` graph
// invalidation tracking, and `linear_group` / `moe_gpu` dispatch for opaque format plugins (`ENGINE_FMT_OPAQUE`).
// Default Tier-1 direct `.safetensors` serving never constructs or calls this helper (0% overhead).
#pragma once

#include "moengine/plugins/format_plugin.hpp"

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
    mutable void* last_stream_ = nullptr;
    mutable bool have_stream_ = false;
    mutable bool multi_stream_ = false;
};

/// Queries a named metadata value from `(vtable, repo)` via `FormatPluginVTable::read_metadata`.
/// Returns false if the hook is null, the key is missing, or the read fails (setting `err`).
bool read_plugin_metadata(const FormatPluginVTable* vtable, PluginRepoHandle repo, const char* key,
                          std::string& out, std::string& err);

/// Binds a tensor name to its fixed device pointer and shape `(rows, cols)` on `(vtable, repo)`.
/// Returns true as a no-op when `vtable->bind_tensor` is null.
bool bind_plugin_tensor(const FormatPluginVTable* vtable, PluginRepoHandle repo, const char* name,
                        const void* dev_ptr, int64_t rows, int64_t cols, std::string& err);

}  // namespace moengine::plugins
