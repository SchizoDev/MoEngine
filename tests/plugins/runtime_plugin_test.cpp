// tests/plugins/runtime_plugin_test.cpp - End-to-end runtime .so plugin loader, ABI rejection,
// CUDA-graph capture/replay of FormatPluginVTable::linear_group & moe_gpu, state_epoch invalidation,
// and TransformPluginVTable KV pack/unpack test.
#include "moengine/platform/dynlib.hpp"
#include "moengine/plugins/gpu_dispatch.hpp"
#include "moengine/plugins/loader.hpp"
#include "moengine/plugins/registry.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}

void test_path_security_and_bad_abi(const std::string& bad_so) {
    using moengine::platform::DynLib;
    using moengine::plugins::PluginRegistry;
    using moengine::plugins::load_runtime_plugin;

    std::string err;
    check(!DynLib::open_path("libmoengine_test_plugin.so", err), "bare filename without '/' refused");
    check(err.find('/') != std::string::npos, "error explains explicit path requirement");

    check(!DynLib::open_path("/nonexistent/moengine_missing_plugin.so", err), "missing path refused");
    check(!DynLib::open_path("/tmp", err), "directory refused");

    PluginRegistry reg;
    check(!load_runtime_plugin(bad_so, reg, err), "ABI mismatch plugin refused");
    check(err.find("ABI version") != std::string::npos, "ABI mismatch error names ABI version");
    check(reg.empty() && reg.all_transforms().empty(), "failed load leaves registry untouched");
}

void test_runtime_load_and_gpu_graph(const std::string& good_so) {
    using moengine::plugins::PluginGpuExecutor;
    using moengine::plugins::PluginRegistry;
    using moengine::plugins::load_runtime_plugin;

    PluginRegistry reg;
    std::string err;
    check(load_runtime_plugin(good_so, reg, err), "load_runtime_plugin succeeds for valid .so");

    const FormatPluginVTable* fmt = reg.find("test_rt_fmt");
    const TransformPluginVTable* xform = reg.find_transform("test_kv_q8");
    check(fmt != nullptr, "format plugin registered by name");
    check(reg.probe("sample.testfmt") == fmt, "format plugin probe matches .testfmt");
    check(xform != nullptr, "transform plugin registered by name");
    check((xform->kind_flags & TRANSFORM_KIND_KV_CACHE) != 0u, "transform plugin advertises KV cache kind");

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        (void) cudaGetLastError();
        std::puts("runtime_plugin_test: no CUDA device; host loader checks passed");
        return;
    }

    // Open format plugin repo and verify GPU executor + CUDA-graph capture/replay + state_epoch invalidation.
    PluginRepoHandle repo = nullptr;
    char cerr[128] = {};
    check(fmt->open("dummy.testfmt", "", &repo, cerr, sizeof(cerr)) == 0 && repo != nullptr, "plugin open succeeds");

    PluginGpuExecutor exec;
    check(exec.init(fmt, repo, /*max_tokens=*/16, err), "PluginGpuExecutor::init allocates workspace");
    check(exec.workspace() != nullptr && exec.workspace_bytes() == 16u * 256u, "workspace matches workspace_bytes()");
    check(exec.has_linear_group() && exec.has_moe_gpu(), "executor exposes both linear_group and moe_gpu");

    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate");
    check(exec.warmup(stream, err), "PluginGpuExecutor::warmup before capture succeeds");
    check(!exec.epoch_changed(), "state_epoch clean right after warmup");

    constexpr int kTokens = 4;
    constexpr int kDim = 8;
    constexpr int kN = kTokens * kDim;
    std::vector<float> h_in(kN), h_mid(kN, 0.0f), h_out(kN, 0.0f);
    for (int i = 0; i < kN; ++i) h_in[i] = static_cast<float>(i + 1);

    float* d_in = nullptr;
    float* d_mid = nullptr;
    float* d_out = nullptr;
    check(cudaMalloc(&d_in, kN * sizeof(float)) == cudaSuccess, "malloc d_in");
    check(cudaMalloc(&d_mid, kN * sizeof(float)) == cudaSuccess, "malloc d_mid");
    check(cudaMalloc(&d_out, kN * sizeof(float)) == cudaSuccess, "malloc d_out");
    check(cudaMemcpyAsync(d_in, h_in.data(), kN * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess,
          "H2D d_in");

    ActView v_in{d_in, ACT_F32, kDim};
    ActView v_mid{d_mid, ACT_F32, kDim};
    ActView v_out{d_out, ACT_F32, kDim};
    const void* weights[2] = {d_in, d_in};
    MoEPlanDev plan{nullptr, nullptr, nullptr, kTokens, 2, 0};

    // Capture linear_group (x * 2 + 1) followed by moe_gpu (mid * 2 + 3) in one CUDA graph!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "begin CUDA graph capture");
    check(exec.linear_group(weights, 2, v_in, v_mid, kTokens, EPILOGUE_STORE, PDL_LAUNCH_NEXT, stream) == 0,
          "linear_group captured cleanly");
    check(exec.moe_gpu(plan, v_mid, v_out, PDL_WAIT_PREV, stream) == 0, "moe_gpu captured cleanly");
    check(cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr, "end CUDA graph capture");
    check(cudaGraphInstantiate(&graph_exec, graph, 0) == cudaSuccess && graph_exec != nullptr,
          "instantiate captured plugin graph");

    check(cudaGraphLaunch(graph_exec, stream) == cudaSuccess, "replay captured plugin graph");
    check(cudaMemcpyAsync(h_out.data(), d_out, kN * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess,
          "D2H d_out");
    check(cudaStreamSynchronize(stream) == cudaSuccess, "sync graph replay");

    bool math_ok = true;
    for (int i = 0; i < kN; ++i) {
        const float expected = (h_in[i] * 2.0f + 1.0f) * 2.0f + 3.0f;
        if (std::fabs(h_out[i] - expected) > 1e-5f) math_ok = false;
    }
    check(math_ok, "captured linear_group + moe_gpu replay produces exact math");

    // Verify state_epoch change detection for graph invalidation.
    check(fmt->warmup(repo, stream) == 0, "second plugin warmup bumps state_epoch");
    check(exec.epoch_changed(), "PluginGpuExecutor detects state_epoch advance for graph invalidation");
    exec.acknowledge_epoch();
    check(!exec.epoch_changed(), "acknowledge_epoch clears epoch_changed");

    // Verify opt-in TransformPluginVTable KV pack/unpack on GPU.
    TransformPluginCtx xctx = nullptr;
    check(xform->create("{}", &xctx, cerr, sizeof(cerr)) == 0 && xctx != nullptr, "transform create");
    check(xform->warmup(xctx, stream) == 0, "transform warmup");
    check(xform->kv_row_bytes(xctx, kDim) == static_cast<size_t>(kDim), "transform kv_row_bytes");

    std::vector<uint16_t> h_bf16(kN), h_bf16_out(kN, 0);
    for (int i = 0; i < kN; ++i) h_bf16[i] = static_cast<uint16_t>((0x3Fu << 8) | (i & 0xFF));
    uint16_t* d_bf16_in = nullptr;
    uint8_t* d_packed = nullptr;
    uint16_t* d_bf16_out = nullptr;
    check(cudaMalloc(&d_bf16_in, kN * sizeof(uint16_t)) == cudaSuccess, "malloc d_bf16_in");
    check(cudaMalloc(&d_packed, kN) == cudaSuccess, "malloc d_packed");
    check(cudaMalloc(&d_bf16_out, kN * sizeof(uint16_t)) == cudaSuccess, "malloc d_bf16_out");
    check(cudaMemcpyAsync(d_bf16_in, h_bf16.data(), kN * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess,
          "H2D bf16");
    check(xform->kv_pack(xctx, d_bf16_in, d_packed, kTokens, kDim, nullptr, 0, stream) == 0, "kv_pack");
    check(xform->kv_unpack(xctx, d_packed, d_bf16_out, kTokens, kDim, nullptr, 0, stream) == 0, "kv_unpack");
    check(cudaMemcpyAsync(h_bf16_out.data(), d_bf16_out, kN * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess,
          "D2H bf16_out");
    check(cudaStreamSynchronize(stream) == cudaSuccess, "sync kv transform");
    bool kv_ok = true;
    for (int i = 0; i < kN; ++i) {
        if (h_bf16_out[i] != static_cast<uint16_t>(h_bf16[i] & 0xFF00u)) kv_ok = false;
    }
    check(kv_ok, "TransformPluginVTable kv_pack/kv_unpack round-trip exact");

    xform->destroy(xctx);
    cudaFree(d_bf16_in);
    cudaFree(d_packed);
    cudaFree(d_bf16_out);
    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaFree(d_in);
    cudaFree(d_mid);
    cudaFree(d_out);
    cudaStreamDestroy(stream);
    exec.release();
    fmt->close(repo);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <libmoengine_test_plugin.so> <libmoengine_bad_abi_plugin.so>\n", argv[0]);
        return 2;
    }
    test_path_security_and_bad_abi(argv[2]);
    test_runtime_load_and_gpu_graph(argv[1]);
    if (fails > 0) {
        std::printf("runtime_plugin_test: %d failure(s)\n", fails);
        return 1;
    }
    std::puts("runtime_plugin_test: ok");
    return 0;
}
