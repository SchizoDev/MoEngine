// tests/plugins/test_runtime_plugin_lib.cu - Minimal runtime .so plugin exporting both FormatPluginVTable
// (with CUDA-graph-safe linear_group & moe_gpu kernels) and TransformPluginVTable (opt-in KV quant transform).
#include "moengine/plugins/format_plugin.hpp"
#include "moengine/plugins/transform_plugin.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>

namespace {

struct TestRepo {
    std::atomic<uint64_t> epoch{1};
    int warmed = 0;
};

__global__ void scale_add_kernel(const float* in_ptr, float* out_ptr, int n, float scale, float bias) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out_ptr[idx] = in_ptr[idx] * scale + bias;
    }
}

__global__ void kv_pack_q8_kernel(const uint16_t* src_bf16, uint8_t* dst_packed, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst_packed[idx] = static_cast<uint8_t>(src_bf16[idx] >> 8);
    }
}

__global__ void kv_unpack_q8_kernel(const uint8_t* src_packed, uint16_t* dst_bf16, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst_bf16[idx] = static_cast<uint16_t>(static_cast<uint16_t>(src_packed[idx]) << 8);
    }
}

int test_probe(const char* path) {
    if (path == nullptr) return 0;
    const size_t len = std::strlen(path);
    return (len > 8 && std::strcmp(path + len - 8, ".testfmt") == 0) ? 1 : 0;
}

int test_open(const char*, const char*, PluginRepoHandle* out_repo, char*, size_t) {
    auto* repo = new TestRepo();
    *out_repo = reinterpret_cast<PluginRepoHandle>(repo);
    return 0;
}

void test_close(PluginRepoHandle repo) {
    delete reinterpret_cast<TestRepo*>(repo);
}

size_t test_workspace_bytes(PluginRepoHandle, int32_t max_tokens) {
    return static_cast<size_t>(max_tokens > 0 ? max_tokens : 1) * 256u;
}

int test_warmup(PluginRepoHandle repo, cudaStream_t) {
    auto* r = reinterpret_cast<TestRepo*>(repo);
    if (r == nullptr) return 1;
    ++r->warmed;
    if (r->warmed > 1) {
        r->epoch.fetch_add(1, std::memory_order_relaxed);
    }
    return 0;
}

uint64_t test_state_epoch(PluginRepoHandle repo) {
    auto* r = reinterpret_cast<TestRepo*>(repo);
    return r != nullptr ? r->epoch.load(std::memory_order_relaxed) : 0;
}

int test_describe_tensor(PluginRepoHandle, const char*, WeightSlabDesc* out) {
    if (out == nullptr) return 1;
    *out = WeightSlabDesc{
        .byte_size = 256,
        .alignment = 256,
        .guard_bytes = 0,
        .engine_fmt = ENGINE_FMT_OPAQUE,
        .n_planes = 1,
        .plane_off = {0, 0, 0},
    };
    return 0;
}

int test_read_tensor(PluginRepoHandle, const char*, void* dst, size_t bytes, char*, size_t) {
    if (dst != nullptr && bytes > 0) std::memset(dst, 0, bytes);
    return 0;
}

int test_linear_group(PluginRepoHandle, const void* const*, int32_t n_mats, const ActView* in_act, ActView* out_act,
                      int32_t n_tokens, uint32_t, void* workspace, size_t workspace_sz, uint32_t,
                      cudaStream_t stream) {
    if (in_act == nullptr || out_act == nullptr || in_act->ptr == nullptr || out_act->ptr == nullptr) return 1;
    if (workspace == nullptr || workspace_sz == 0) return 2;
    const int n = n_tokens * in_act->ld;
    if (n <= 0) return 0;
    const int threads = 128;
    const int blocks = (n + threads - 1) / threads;
    scale_add_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const float*>(in_act->ptr), static_cast<float*>(out_act->ptr), n,
        static_cast<float>(n_mats > 0 ? n_mats : 1), 1.0f);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}

int test_moe_gpu(PluginRepoHandle, const MoEPlanDev* dev_plan, const ActView* in_act, ActView* out_act,
                 void* workspace, size_t workspace_sz, uint32_t, cudaStream_t stream) {
    if (dev_plan == nullptr || in_act == nullptr || out_act == nullptr) return 1;
    if (workspace == nullptr || workspace_sz == 0) return 2;
    const int n = dev_plan->n_tokens * in_act->ld;
    if (n <= 0) return 0;
    const int threads = 128;
    const int blocks = (n + threads - 1) / threads;
    scale_add_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const float*>(in_act->ptr), static_cast<float*>(out_act->ptr), n, 2.0f, 3.0f);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}

const FormatPluginVTable kFormatVTable = {
    .name = "test_rt_fmt",
    .abi_version = MOENGINE_FORMAT_PLUGIN_ABI_VERSION,
    .probe = test_probe,
    .open = test_open,
    .close = test_close,
    .workspace_bytes = test_workspace_bytes,
    .warmup = test_warmup,
    .state_epoch = test_state_epoch,
    .describe_tensor = test_describe_tensor,
    .describe_expert = nullptr,
    .read_tensor = test_read_tensor,
    .read_expert = nullptr,
    .linear_group = test_linear_group,
    .moe_gpu = test_moe_gpu,
    .cpu_act_stride = nullptr,
    .cpu_quant_act = nullptr,
    .moe_cpu = nullptr,
    .describe_container = nullptr,
    .bind_tensor = nullptr,
    .read_metadata = nullptr,
};

struct TestTransformCtx {
    uint64_t epoch = 1;
};

int xform_create(const char*, TransformPluginCtx* out_ctx, char*, size_t) {
    *out_ctx = new TestTransformCtx();
    return 0;
}

void xform_destroy(TransformPluginCtx ctx) {
    delete static_cast<TestTransformCtx*>(ctx);
}

size_t xform_workspace_bytes(TransformPluginCtx, int32_t) { return 0; }

int xform_warmup(TransformPluginCtx ctx, cudaStream_t) {
    auto* c = static_cast<TestTransformCtx*>(ctx);
    return c != nullptr ? 0 : 1;
}

uint64_t xform_state_epoch(TransformPluginCtx ctx) {
    auto* c = static_cast<TestTransformCtx*>(ctx);
    return c != nullptr ? c->epoch : 0;
}

size_t xform_kv_row_bytes(TransformPluginCtx, int32_t head_dim) {
    return static_cast<size_t>(head_dim > 0 ? head_dim : 0);
}

int xform_kv_pack(TransformPluginCtx, const void* src_bf16, void* dst_packed, int32_t n_rows, int32_t head_dim,
                  void*, size_t, cudaStream_t stream) {
    const int n = n_rows * head_dim;
    if (n <= 0) return 0;
    const int threads = 128;
    const int blocks = (n + threads - 1) / threads;
    kv_pack_q8_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint16_t*>(src_bf16), static_cast<uint8_t*>(dst_packed), n);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

int xform_kv_unpack(TransformPluginCtx, const void* src_packed, void* dst_bf16, int32_t n_rows, int32_t head_dim,
                    void*, size_t, cudaStream_t stream) {
    const int n = n_rows * head_dim;
    if (n <= 0) return 0;
    const int threads = 128;
    const int blocks = (n + threads - 1) / threads;
    kv_unpack_q8_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(src_packed), static_cast<uint16_t*>(dst_bf16), n);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

const TransformPluginVTable kTransformVTable = {
    .name = "test_kv_q8",
    .effect_summary = "truncates BF16 KV entries to top 8 bits (lossy test transform)",
    .abi_version = MOENGINE_TRANSFORM_PLUGIN_ABI_VERSION,
    .kind_flags = TRANSFORM_KIND_KV_CACHE,
    .create = xform_create,
    .destroy = xform_destroy,
    .workspace_bytes = xform_workspace_bytes,
    .warmup = xform_warmup,
    .state_epoch = xform_state_epoch,
    .kv_row_bytes = xform_kv_row_bytes,
    .kv_pack = xform_kv_pack,
    .kv_unpack = xform_kv_unpack,
    .transform_logits = nullptr,
    .tier = TRANSFORM_TIER_LOSSY_APPROXIMATE,
};

}  // namespace

extern "C" const FormatPluginVTable* moengine_format_plugin_entry(void) {
    return &kFormatVTable;
}

extern "C" const TransformPluginVTable* moengine_transform_plugin_entry(void) {
    return &kTransformVTable;
}
