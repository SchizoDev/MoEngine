// plugins/gguf/gguf_gpu_test.cu - Blackwell GPU parity & width-invariance test for all GGUF K/IQ/legacy quant kernels.
#include "gguf_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++g_fail;
}

uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x3FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

void put_f16(uint8_t* p, float x) {
    const uint16_t h = f32_to_f16(x);
    p[0] = static_cast<uint8_t>(h & 0xFFu);
    p[1] = static_cast<uint8_t>(h >> 8);
}

uint32_t rng_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float rng_f(uint32_t& s) { return (static_cast<float>(rng_next(s) >> 8) / 16777216.0f) * 2.0f - 1.0f; }

struct FmtSpec {
    uint32_t type;
    const char* name;
    int blk_elems;
    int blk_bytes;
    int d_off0;
    int d_off1;
};

void fill_valid_blocks(const FmtSpec& spec, int64_t rows, int64_t cols, std::vector<uint8_t>& out, uint32_t& s) {
    const int64_t n_blocks = rows * (cols / spec.blk_elems);
    out.resize(static_cast<size_t>(n_blocks) * static_cast<size_t>(spec.blk_bytes));
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<uint8_t>(rng_next(s) >> 24);
    for (int64_t b = 0; b < n_blocks; ++b) {
        uint8_t* p = out.data() + static_cast<size_t>(b) * static_cast<size_t>(spec.blk_bytes);
        if (spec.d_off0 >= 0) put_f16(p + spec.d_off0, 0.02f * rng_f(s));
        if (spec.d_off1 >= 0) put_f16(p + spec.d_off1, 0.01f * std::fabs(rng_f(s)));
    }
}

void test_format(moengine_gguf_gpu::Context* ctx, void* ws, size_t ws_bytes, const FmtSpec& spec) {
    constexpr int64_t kRows = 128;
    constexpr int64_t kCols = 512;
    uint32_t s = 1000u + spec.type * 97u;

    std::vector<uint8_t> h_w;
    fill_valid_blocks(spec, kRows, kCols, h_w, s);

    std::vector<float> w_f32(static_cast<size_t>(kRows * kCols), 0.0f);
    if (!moengine_gguf_gpu::dequant_matrix_cpu(spec.type, h_w.data(), h_w.size(), kRows, kCols, w_f32.data())) {
        check(false, spec.name);
        return;
    }

    uint8_t* d_w = nullptr;
    cudaMalloc(&d_w, h_w.size());
    cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);

    std::vector<float> y_t1_row0;
    for (int T : {1, 4, 8, 16, 32, 64}) {
        std::vector<float> h_x(static_cast<size_t>(T * kCols));
        uint32_t xs = 7777u;
        for (float& v : h_x) v = rng_f(xs);

        // FP64 CPU reference
        std::vector<float> y_ref(static_cast<size_t>(T * kRows), 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int64_t r = 0; r < kRows; ++r) {
                double acc = 0.0;
                for (int64_t c = 0; c < kCols; ++c) {
                    acc += static_cast<double>(w_f32[static_cast<size_t>(r * kCols + c)]) *
                           static_cast<double>(h_x[static_cast<size_t>(t * kCols + c)]);
                }
                y_ref[static_cast<size_t>(t * kRows + r)] = static_cast<float>(acc);
            }
        }

        float *d_x = nullptr, *d_y = nullptr;
        cudaMalloc(&d_x, h_x.size() * 4u);
        cudaMalloc(&d_y, y_ref.size() * 4u);
        cudaMemcpy(d_x, h_x.data(), h_x.size() * 4u, cudaMemcpyHostToDevice);

        const int rc = moengine_gguf_gpu::linear_f32(ctx, spec.type, d_w, kRows, kCols, d_x, d_y, T, ws, ws_bytes, nullptr);
        std::vector<float> y_gpu(y_ref.size(), 0.0f);
        cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4u, cudaMemcpyDeviceToHost);

        float max_abs = 0.0f;
        float max_ref = 1e-6f;
        int non_finite = 0;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            if (!std::isfinite(y_gpu[i])) ++non_finite;
            max_abs = std::max(max_abs, std::fabs(y_gpu[i] - y_ref[i]));
            max_ref = std::max(max_ref, std::fabs(y_ref[i]));
        }
        const float rel = max_abs / max_ref;
        // Decode/verify GEMV (T <= 32) runs pure FP32 FMA (rel < 1e-4); prefill (T > 32) uses BF16 Tensor Cores (rel < 1e-2).
        const float tol = T <= 32 ? 1e-4f : 1e-2f;
        char msg[160];
        std::snprintf(msg, sizeof(msg), "%-7s T=%2d rc=%d max_abs=%.3e rel=%.3e non_finite=%d",
                      spec.name, T, rc, max_abs, rel, non_finite);
        check(rc == 0 && non_finite == 0 && rel < tol, msg);

        if (T == 1) {
            y_t1_row0.assign(y_gpu.begin(), y_gpu.begin() + kRows);
        } else if (T <= 32) {
            // Width-invariance check: token 0 output at T=4,8,16,32 must match T=1 bit-for-bit!
            float wdiff = 0.0f;
            for (int64_t r = 0; r < kRows; ++r)
                wdiff = std::max(wdiff, std::fabs(y_gpu[static_cast<size_t>(r)] - y_t1_row0[static_cast<size_t>(r)]));
            std::snprintf(msg, sizeof(msg), "%-7s T=%2d width-invariant vs T=1 (diff=%.3e)", spec.name, T, wdiff);
            check(wdiff == 0.0f, msg);
        }

        cudaFree(d_x);
        cudaFree(d_y);
    }
    cudaFree(d_w);
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }

    moengine_gguf_gpu::Context* ctx = moengine_gguf_gpu::create_context();
    check(moengine_gguf_gpu::warmup(ctx, nullptr) == 0, "gguf_gpu warmup");
    const size_t ws_bytes = moengine_gguf_gpu::workspace_bytes(64, 512);
    void* ws = nullptr;
    check(cudaMalloc(&ws, ws_bytes) == cudaSuccess, "alloc workspace");

    const FmtSpec fmts[] = {
        {14, "Q6_K",   256, 210, 208, -1},
        {13, "Q5_K",   256, 176, 0,   2},
        {12, "Q4_K",   256, 144, 0,   2},
        {11, "Q3_K",   256, 110, 108, -1},
        {10, "Q2_K",   256, 84,  80,  82},
        {23, "IQ4_XS", 256, 136, 0,   -1},
        {20, "IQ4_NL", 32,  18,  0,   -1},
        {2,  "Q4_0",   32,  18,  0,   -1},
        {3,  "Q4_1",   32,  20,  0,   2},
        {6,  "Q5_0",   32,  22,  0,   -1},
        {7,  "Q5_1",   32,  24,  0,   2},
        {8,  "Q8_0",   32,  34,  0,   -1},
    };
    for (const FmtSpec& f : fmts) test_format(ctx, ws, ws_bytes, f);

    cudaFree(ws);
    moengine_gguf_gpu::destroy_context(ctx);

    if (g_fail > 0) {
        std::printf("plugin_gguf_gpu_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::puts("plugin_gguf_gpu_test: ok");
    return 0;
}
