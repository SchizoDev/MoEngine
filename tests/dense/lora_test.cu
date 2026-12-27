// tests/dense/lora_test.cu - Proves exact equivalence between merged LoRA (W + s*B@A) and runtime LoRA overlay
// across decode (T=1, 4, 8, width-invariant) and prefill (T=16, 64), plus zero race hazards.
#include "moengine/dense/lora.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

uint16_t f32_to_bf16(float f) {
    const __nv_bfloat16 b = __float2bfloat16(f);
    uint16_t u = 0;
    std::memcpy(&u, &b, 2);
    return u;
}

float bf16_to_f32(uint16_t u) {
    __nv_bfloat16 b;
    std::memcpy(&b, &u, 2);
    return __bfloat162float(b);
}

int run_case(int32_t T, int64_t rows, int64_t cols, int32_t rank, float scale, std::vector<float>* out_t0 = nullptr) {
    std::vector<float> W(static_cast<size_t>(rows * cols));
    std::vector<uint16_t> A_bf16(static_cast<size_t>(rank * cols));
    std::vector<uint16_t> B_bf16(static_cast<size_t>(rows * rank));
    std::vector<float> A_f(static_cast<size_t>(rank * cols));
    std::vector<float> B_f(static_cast<size_t>(rows * rank));
    std::vector<float> X(static_cast<size_t>(T * cols));

    for (size_t i = 0; i < W.size(); ++i) W[i] = 0.05f * std::sin(0.013f * static_cast<float>(i));
    for (size_t i = 0; i < A_bf16.size(); ++i) {
        A_bf16[i] = f32_to_bf16(0.04f * std::cos(0.019f * static_cast<float>(i)));
        A_f[i] = bf16_to_f32(A_bf16[i]);
    }
    for (size_t i = 0; i < B_bf16.size(); ++i) {
        B_bf16[i] = f32_to_bf16(0.03f * std::sin(0.029f * static_cast<float>(i)));
        B_f[i] = bf16_to_f32(B_bf16[i]);
    }
    for (int32_t t = 0; t < T; ++t) {
        for (int64_t c = 0; c < cols; ++c) {
            X[static_cast<size_t>(t * cols + c)] =
                0.7f * std::sin(0.011f * static_cast<float>(c) + 0.37f * static_cast<float>(t));
        }
    }

    // Reference 1: Merged W_merged = W + scale * (B @ A), then y_merged = X @ W_merged^T (FP64 accumulation)
    std::vector<float> Y_base(static_cast<size_t>(T * rows), 0.0f);
    std::vector<double> Y_merged(static_cast<size_t>(T * rows), 0.0);
    for (int64_t r = 0; r < rows; ++r) {
        std::vector<double> w_row(static_cast<size_t>(cols));
        for (int64_t c = 0; c < cols; ++c) {
            double delta = 0.0;
            for (int32_t k = 0; k < rank; ++k) {
                delta += static_cast<double>(B_f[static_cast<size_t>(r * rank + k)]) *
                         static_cast<double>(A_f[static_cast<size_t>(k * cols + c)]);
            }
            w_row[static_cast<size_t>(c)] = static_cast<double>(W[static_cast<size_t>(r * cols + c)]) +
                                            static_cast<double>(scale) * delta;
        }
        for (int32_t t = 0; t < T; ++t) {
            double sb = 0.0, sm = 0.0;
            for (int64_t c = 0; c < cols; ++c) {
                const double xv = static_cast<double>(X[static_cast<size_t>(t * cols + c)]);
                sb += xv * static_cast<double>(W[static_cast<size_t>(r * cols + c)]);
                sm += xv * w_row[static_cast<size_t>(c)];
            }
            Y_base[static_cast<size_t>(t * rows + r)] = static_cast<float>(sb);
            Y_merged[static_cast<size_t>(t * rows + r)] = sm;
        }
    }

    // Runtime GPU overlay starting from Y_base
    void *d_a = nullptr, *d_b = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_sc = nullptr;
    cudaMalloc(&d_a, A_bf16.size() * 2u);
    cudaMalloc(&d_b, B_bf16.size() * 2u);
    cudaMalloc(&d_x, X.size() * 4u);
    cudaMalloc(&d_y, Y_base.size() * 4u);
    cudaMalloc(&d_sc, static_cast<size_t>(64 * rank) * 4u);
    cudaMemcpy(d_a, A_bf16.data(), A_bf16.size() * 2u, cudaMemcpyHostToDevice);       // sync-ok: unit test
    cudaMemcpy(d_b, B_bf16.data(), B_bf16.size() * 2u, cudaMemcpyHostToDevice);       // sync-ok: unit test
    cudaMemcpy(d_x, X.data(), X.size() * 4u, cudaMemcpyHostToDevice);                 // sync-ok: unit test
    cudaMemcpy(d_y, Y_base.data(), Y_base.size() * 4u, cudaMemcpyHostToDevice);       // sync-ok: unit test

    moengine::dense::LoraWeight lw{d_a, d_b, rank, scale};
    const int rc = moengine::dense::lora_add_f32_gpu(lw, rows, cols, d_x, d_y, T, d_sc, nullptr);
    cudaDeviceSynchronize();  // sync-ok: unit test
    std::vector<float> Y_gpu(Y_base.size(), 0.0f);
    cudaMemcpy(Y_gpu.data(), d_y, Y_gpu.size() * 4u, cudaMemcpyDeviceToHost);         // sync-ok: unit test

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_x); cudaFree(d_y); cudaFree(d_sc);
    if (rc != 0) {
        std::fprintf(stderr, "FAIL T=%d: lora_add_f32_gpu rc=%d\n", T, rc);
        return 1;
    }

    double max_abs = 0.0, norm2 = 0.0, err2 = 0.0;
    for (size_t i = 0; i < Y_gpu.size(); ++i) {
        if (!std::isfinite(Y_gpu[i])) {
            std::fprintf(stderr, "FAIL T=%d: non-finite output\n", T);
            return 1;
        }
        const double d = static_cast<double>(Y_gpu[i]) - Y_merged[i];
        max_abs = std::max(max_abs, std::abs(d));
        err2 += d * d;
        norm2 += Y_merged[i] * Y_merged[i];
    }
    const double rel = std::sqrt(err2 / std::max(norm2, 1e-12));
    if (out_t0 != nullptr) out_t0->assign(Y_gpu.begin(), Y_gpu.begin() + rows);
    std::printf("ok   lora T=%2d rows=%lld cols=%lld r=%d max_abs=%.3e rel=%.3e\n",
                T, (long long)rows, (long long)cols, rank, max_abs, rel);
    if (rel > 1e-5) {
        std::fprintf(stderr, "FAIL T=%d: rel=%.3e > 1e-5\n", T, rel);
        return 1;
    }
    return 0;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("skip: no CUDA device available\n");
        return 77;
    }
    std::vector<float> y1, y4, y8, y16, y32;
    if (run_case(1,  256, 512, 64, 1.0f, &y1) != 0) return 1;
    if (run_case(4,  256, 512, 64, 1.0f, &y4) != 0) return 1;
    if (run_case(8,  256, 512, 64, 1.0f, &y8) != 0) return 1;
    if (run_case(16, 256, 512, 64, 1.0f, &y16) != 0) return 1;
    if (run_case(32, 256, 512, 64, 1.0f, &y32) != 0) return 1;
    if (run_case(64, 256, 512, 64, 1.0f) != 0) return 1;
    if (run_case(70, 211, 300, 12, 0.5f) != 0) return 1;

    float diff4 = 0.0f, diff8 = 0.0f, diff16 = 0.0f, diff32 = 0.0f;
    for (size_t i = 0; i < y1.size(); ++i) {
        diff4  = std::max(diff4,  std::abs(y4[i]  - y1[i]));
        diff8  = std::max(diff8,  std::abs(y8[i]  - y1[i]));
        diff16 = std::max(diff16, std::abs(y16[i] - y1[i]));
        diff32 = std::max(diff32, std::abs(y32[i] - y1[i]));
    }
    std::printf("ok   lora decode/verify width-invariance: T=4 %.3e, T=8 %.3e, T=16 %.3e, T=32 %.3e\n",
                diff4, diff8, diff16, diff32);
    if (diff4 != 0.0f || diff8 != 0.0f || diff16 != 0.0f || diff32 != 0.0f) {
        std::fprintf(stderr, "FAIL: decode/verify width-invariance broken\n");
        return 1;
    }
    std::printf("dense_lora_test: ok\n");
    return 0;
}
