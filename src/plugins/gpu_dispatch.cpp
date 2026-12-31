// src/plugins/gpu_dispatch.cpp - CUDA-graph-safe Tier-2 plugin GPU execution helper.
#include "moengine/plugins/gpu_dispatch.hpp"

#include <cuda_runtime.h>

namespace moengine::plugins {

PluginGpuExecutor::~PluginGpuExecutor() { release(); }

bool PluginGpuExecutor::init(const FormatPluginVTable* vtable, PluginRepoHandle repo, int32_t max_tokens,
                             std::string& err) {
    err.clear();
    release();
    if (vtable == nullptr || repo == nullptr) {
        err = "plugin GPU executor: null vtable or repo handle";
        return false;
    }
    const size_t need = vtable->workspace_bytes != nullptr ? vtable->workspace_bytes(repo, max_tokens) : 0;
    if (need > 0) {
        const cudaError_t ce = cudaMalloc(&workspace_, need);
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("plugin GPU executor: failed to allocate ") + std::to_string(need) +
                  " bytes of workspace: " + cudaGetErrorString(ce);
            workspace_ = nullptr;
            return false;
        }
        workspace_bytes_ = need;
    }
    vtable_ = vtable;
    repo_ = repo;
    last_epoch_ = vtable_->state_epoch != nullptr ? vtable_->state_epoch(repo_) : 0;
    return true;
}

void PluginGpuExecutor::release() {
    if (workspace_ != nullptr) {
        int prev_dev = -1;
        const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        cudaPointerAttributes attr{};
        bool switched = false;
        if (cudaPointerGetAttributes(&attr, workspace_) == cudaSuccess && attr.device >= 0 &&
            (!have_prev || attr.device != prev_dev)) {
            if (cudaSetDevice(attr.device) == cudaSuccess) {
                switched = true;
            }
        }
        if (stream_used_) {
            // sync-ok: teardown before cudaFree(workspace_); caller-owned streams may already be destroyed.
            (void) cudaDeviceSynchronize();
        }
        (void) cudaFree(workspace_);
        (void) cudaGetLastError();
        if (switched && have_prev) {
            (void) cudaSetDevice(prev_dev);
        }
        workspace_ = nullptr;
    }
    workspace_bytes_ = 0;
    vtable_ = nullptr;
    repo_ = nullptr;
    last_epoch_ = 0;
    stream_used_ = false;
}

bool PluginGpuExecutor::warmup(cudaStream_t stream, std::string& err) {
    err.clear();
    if (!bound()) {
        err = "plugin GPU executor: not initialized";
        return false;
    }
    stream_used_ = true;
    if (vtable_->warmup != nullptr) {
        const int rc = vtable_->warmup(repo_, stream);
        if (rc != 0) {
            err = "plugin '" + std::string(vtable_->name ? vtable_->name : "") +
                  "' warmup failed (code " + std::to_string(rc) + ")";
            return false;
        }
    }
    last_epoch_ = state_epoch();
    return true;
}

uint64_t PluginGpuExecutor::state_epoch() const {
    if (!bound() || vtable_->state_epoch == nullptr) return 0;
    return vtable_->state_epoch(repo_);
}

bool PluginGpuExecutor::epoch_changed() const {
    return bound() && state_epoch() != last_epoch_;
}

void PluginGpuExecutor::acknowledge_epoch() {
    last_epoch_ = state_epoch();
}

int PluginGpuExecutor::linear_group(const void* const* weight_ptrs, int32_t n_mats, const ActView& in_act,
                                    ActView& out_act, int32_t n_tokens, uint32_t epilogue, uint32_t pdl_flags,
                                    cudaStream_t stream) const {
    if (!has_linear_group()) return -1;
    stream_used_ = true;
    return vtable_->linear_group(repo_, weight_ptrs, n_mats, &in_act, &out_act, n_tokens, epilogue, workspace_,
                                 workspace_bytes_, pdl_flags, stream);
}

int PluginGpuExecutor::moe_gpu(const MoEPlanDev& dev_plan, const ActView& in_act, ActView& out_act, uint32_t pdl_flags,
                               cudaStream_t stream) const {
    if (!has_moe_gpu()) return -1;
    stream_used_ = true;
    return vtable_->moe_gpu(repo_, &dev_plan, &in_act, &out_act, workspace_, workspace_bytes_, pdl_flags, stream);
}

bool PluginGpuExecutor::bind_tensor(const char* name, const void* dev_ptr, int64_t rows, int64_t cols,
                                    std::string& err) const {
    return bind_plugin_tensor(vtable_, repo_, name, dev_ptr, rows, cols, err);
}

bool PluginGpuExecutor::read_metadata(const char* key, std::string& out, std::string& err) const {
    return read_plugin_metadata(vtable_, repo_, key, out, err);
}

bool bind_plugin_tensor(const FormatPluginVTable* vtable, PluginRepoHandle repo, const char* name,
                        const void* dev_ptr, int64_t rows, int64_t cols, std::string& err) {
    err.clear();
    if (vtable == nullptr || repo == nullptr) {
        err = "plugin bind_tensor: null vtable or repo handle";
        return false;
    }
    if (vtable->bind_tensor == nullptr) return true;
    char buf[256] = {};
    const int rc = vtable->bind_tensor(repo, name, dev_ptr, rows, cols, buf, sizeof(buf));
    if (rc != 0) {
        err = buf[0] != '\0' ? std::string(buf)
                             : ("plugin '" + std::string(vtable->name ? vtable->name : "") +
                                "' bind_tensor failed for '" + std::string(name ? name : "") + "'");
        return false;
    }
    return true;
}

bool read_plugin_metadata(const FormatPluginVTable* vtable, PluginRepoHandle repo, const char* key,
                          std::string& out, std::string& err) {
    out.clear();
    err.clear();
    if (vtable == nullptr || repo == nullptr || key == nullptr) {
        err = "plugin read_metadata: null vtable, repo, or key";
        return false;
    }
    if (vtable->read_metadata == nullptr) {
        err = "plugin '" + std::string(vtable->name ? vtable->name : "") + "' does not implement read_metadata";
        return false;
    }
    size_t need = 0;
    char buf[256] = {};
    int rc = vtable->read_metadata(repo, key, nullptr, &need, buf, sizeof(buf));
    if (rc != 0) {
        err = buf[0] != '\0' ? std::string(buf)
                             : ("plugin metadata key '" + std::string(key) + "' not found");
        return false;
    }
    if (need == 0) return true;
    constexpr size_t kMaxMetaBytes = 64ull << 20;
    if (need > kMaxMetaBytes) {
        err = "plugin metadata value exceeds 64 MiB limit for '" + std::string(key) + "'";
        return false;
    }
    out.resize(need);
    size_t got = need;
    rc = vtable->read_metadata(repo, key, out.data(), &got, buf, sizeof(buf));
    if (rc != 0) {
        out.clear();
        err = buf[0] != '\0' ? std::string(buf)
                             : ("plugin metadata read failed for '" + std::string(key) + "'");
        return false;
    }
    if (got > need) {
        out.clear();
        err = "plugin metadata read exceeded allocated buffer for '" + std::string(key) + "'";
        return false;
    }
    out.resize(got);
    return true;
}

TransformGpuExecutor::~TransformGpuExecutor() { release(); }

bool TransformGpuExecutor::init(const TransformPluginVTable* vtable, const char* config_json, int32_t max_tokens,
                                std::string& err) {
    err.clear();
    release();
    if (vtable == nullptr || vtable->create == nullptr || vtable->destroy == nullptr) {
        err = "transform GPU executor: null vtable or lifecycle hooks";
        return false;
    }
    char cbuf[512] = {};
    TransformPluginCtx new_ctx = nullptr;
    const int rc = vtable->create(config_json ? config_json : "{}", &new_ctx, cbuf, sizeof(cbuf));
    if (rc != 0 || new_ctx == nullptr) {
        err = cbuf[0] != '\0' ? std::string(cbuf)
                              : ("transform plugin '" + std::string(vtable->name ? vtable->name : "") + "' create failed");
        return false;
    }
    const size_t need = vtable->workspace_bytes != nullptr ? vtable->workspace_bytes(new_ctx, max_tokens) : 0;
    if (need > 0) {
        for (int s = 0; s < static_cast<int>(StreamSlot::Count); ++s) {
            const cudaError_t ce = cudaMalloc(&workspace_[s], need);
            if (ce != cudaSuccess) {
                (void) cudaGetLastError();
                for (int j = 0; j < s; ++j) {
                    (void) cudaFree(workspace_[j]);
                    workspace_[j] = nullptr;
                }
                vtable->destroy(new_ctx);
                err = std::string("transform GPU executor: failed to allocate ") + std::to_string(need) +
                      " bytes for stream slot " + std::to_string(s) + ": " + cudaGetErrorString(ce);
                return false;
            }
        }
        workspace_bytes_ = need;
    }
    vtable_ = vtable;
    ctx_ = new_ctx;
    last_epoch_ = vtable_->state_epoch != nullptr ? vtable_->state_epoch(ctx_) : 0;
    return true;
}

void TransformGpuExecutor::release() {
    bool any_ws = false;
    for (int s = 0; s < static_cast<int>(StreamSlot::Count); ++s) {
        if (workspace_[s] != nullptr) any_ws = true;
    }
    if (any_ws) {
        if (stream_used_) {
            // sync-ok: teardown before cudaFree(workspace_); caller-owned streams may already be destroyed.
            (void) cudaDeviceSynchronize();
        }
        for (int s = 0; s < static_cast<int>(StreamSlot::Count); ++s) {
            if (workspace_[s] != nullptr) {
                (void) cudaFree(workspace_[s]);
                workspace_[s] = nullptr;
            }
        }
        (void) cudaGetLastError();
    }
    if (vtable_ != nullptr && ctx_ != nullptr && vtable_->destroy != nullptr) {
        vtable_->destroy(ctx_);
    }
    workspace_bytes_ = 0;
    vtable_ = nullptr;
    ctx_ = nullptr;
    last_epoch_ = 0;
    stream_used_ = false;
}

bool TransformGpuExecutor::warmup(cudaStream_t stream, std::string& err) {
    err.clear();
    if (!bound()) {
        err = "transform GPU executor: not initialized";
        return false;
    }
    stream_used_ = true;
    if (vtable_->warmup != nullptr) {
        const int rc = vtable_->warmup(ctx_, stream);
        if (rc != 0) {
            err = "transform plugin '" + std::string(vtable_->name ? vtable_->name : "") +
                  "' warmup failed (code " + std::to_string(rc) + ")";
            return false;
        }
    }
    last_epoch_ = state_epoch();
    return true;
}

uint64_t TransformGpuExecutor::state_epoch() const {
    if (!bound() || vtable_->state_epoch == nullptr) return 0;
    return vtable_->state_epoch(ctx_);
}

bool TransformGpuExecutor::epoch_changed() const {
    return bound() && state_epoch() != last_epoch_;
}

void TransformGpuExecutor::acknowledge_epoch() {
    last_epoch_ = state_epoch();
}

bool TransformGpuExecutor::supports_linear(const char* arch, const char* op_role, uint32_t weight_fmt,
                                           int32_t rows, int32_t cols) const {
    if (!has_linear_override()) return false;
    return vtable_->supports_linear(ctx_, arch, op_role, weight_fmt, rows, cols) != 0;
}

int TransformGpuExecutor::linear_override(const LinearOverrideDesc& desc, StreamSlot slot, cudaStream_t stream) const {
    if (!has_linear_override()) return -1;
    const int idx = (slot == StreamSlot::Side) ? 1 : 0;
    stream_used_ = true;
    return vtable_->linear_override(ctx_, &desc, workspace_[idx], workspace_bytes_, stream);
}

int TransformGpuExecutor::moe_route_score_bias(const MoERouteViewDev& view, StreamSlot slot, cudaStream_t stream) const {
    if (!has_moe_route_score_bias()) return -1;
    const int idx = (slot == StreamSlot::Side) ? 1 : 0;
    stream_used_ = true;
    return vtable_->moe_route_score_bias(ctx_, &view, workspace_[idx], workspace_bytes_, stream);
}

int TransformGpuExecutor::moe_route_post_topk(const MoERouteViewDev& view, StreamSlot slot, cudaStream_t stream) const {
    if (!has_moe_route_post_topk()) return -1;
    const int idx = (slot == StreamSlot::Side) ? 1 : 0;
    stream_used_ = true;
    return vtable_->moe_route_post_topk(ctx_, &view, workspace_[idx], workspace_bytes_, stream);
}

int TransformGpuExecutor::spec_verify_accept_host(const SpecVerifyHostDesc& desc) const {
    if (!has_spec_verify()) return 0;
    return vtable_->spec_verify_accept_host(ctx_, &desc);
}

bool TransformGpuExecutor::supports_weight_repack(const WeightRepackQuery& query, uint32_t& out_dst_fmt,
                                                  uint64_t& out_dst_bytes, uint64_t& out_src_chunk_bytes,
                                                  uint64_t& out_dst_chunk_bytes) const {
    if (!has_weight_repack()) return false;
    return vtable_->supports_weight_repack(ctx_, &query, &out_dst_fmt, &out_dst_bytes,
                                           &out_src_chunk_bytes, &out_dst_chunk_bytes) != 0;
}

int TransformGpuExecutor::repack_weight_chunk(const WeightRepackQuery& query, const void* src_host, uint64_t src_bytes,
                                              void* dst_host, uint64_t dst_bytes, std::string& err) const {
    if (!has_weight_repack()) {
        err = "transform plugin does not support weight repacking";
        return -1;
    }
    char buf[256] = {};
    const int rc = vtable_->repack_weight_chunk(ctx_, &query, src_host, src_bytes, dst_host, dst_bytes,
                                                buf, sizeof(buf));
    if (rc != 0) {
        err = buf[0] != '\0' ? std::string(buf) : "transform plugin weight repack chunk failed";
    }
    return rc;
}

}  // namespace moengine::plugins
