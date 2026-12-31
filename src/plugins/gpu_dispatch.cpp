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
        if (multi_stream_) {
            (void) cudaDeviceSynchronize();
        } else if (have_stream_) {
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(last_stream_));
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
    last_stream_ = nullptr;
    have_stream_ = false;
    multi_stream_ = false;
}

bool PluginGpuExecutor::warmup(cudaStream_t stream, std::string& err) {
    err.clear();
    if (!bound()) {
        err = "plugin GPU executor: not initialized";
        return false;
    }
    void* const s = static_cast<void*>(stream);
    if (!multi_stream_) {
        if (!have_stream_) {
            last_stream_ = s;
            have_stream_ = true;
        } else if (last_stream_ != s) {
            multi_stream_ = true;
        }
    }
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
    void* const s = static_cast<void*>(stream);
    if (!multi_stream_) {
        if (!have_stream_) {
            last_stream_ = s;
            have_stream_ = true;
        } else if (last_stream_ != s) {
            multi_stream_ = true;
        }
    }
    return vtable_->linear_group(repo_, weight_ptrs, n_mats, &in_act, &out_act, n_tokens, epilogue, workspace_,
                                 workspace_bytes_, pdl_flags, stream);
}

int PluginGpuExecutor::moe_gpu(const MoEPlanDev& dev_plan, const ActView& in_act, ActView& out_act, uint32_t pdl_flags,
                               cudaStream_t stream) const {
    if (!has_moe_gpu()) return -1;
    void* const s = static_cast<void*>(stream);
    if (!multi_stream_) {
        if (!have_stream_) {
            last_stream_ = s;
            have_stream_ = true;
        } else if (last_stream_ != s) {
            multi_stream_ = true;
        }
    }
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

}  // namespace moengine::plugins
