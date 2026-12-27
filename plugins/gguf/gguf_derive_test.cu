// plugins/gguf/gguf_derive_test.cu - Blackwell GPU tests for Option A (imatrix quantizers) and Option B (.gguf_hdrs).
#include "gguf_derive.hpp"
#include "gguf_kernels.cuh"
#include "gguf_quant.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct TypeCase {
    uint32_t ggml_type;
    const char* name;
    double max_rel_rmse;
};

int run_type_test(const TypeCase& tc) {
    constexpr int64_t kRows = 64;
    constexpr int64_t kCols = 512;
    const size_t n = static_cast<size_t>(kRows * kCols);

    std::vector<float> h_f32(n);
    std::vector<uint16_t> h_bf16(n);
    std::vector<float> h_im(static_cast<size_t>(kCols));
    double norm_ref2 = 0.0;
    for (int64_t r = 0; r < kRows; ++r) {
        for (int64_t c = 0; c < kCols; ++c) {
            const float v = 0.08f * std::sin(0.017f * static_cast<float>(r * 13 + c)) +
                            0.03f * std::cos(0.053f * static_cast<float>(r + c * 7));
            const __nv_bfloat16 bv = __float2bfloat16(v);
            uint16_t bits = 0;
            std::memcpy(&bits, &bv, 2);
            h_bf16[static_cast<size_t>(r * kCols + c)] = bits;
            const float bf_f = __bfloat162float(bv);
            h_f32[static_cast<size_t>(r * kCols + c)] = bf_f;
            norm_ref2 += static_cast<double>(bf_f) * static_cast<double>(bf_f);
        }
    }
    for (int64_t c = 0; c < kCols; ++c) {
        h_im[static_cast<size_t>(c)] = 1.0f + 5.0f * (static_cast<float>(c % 17) / 16.0f);
    }

    const size_t q_bytes = static_cast<size_t>(kRows) * moengine_gguf_quant::row_bytes(tc.ggml_type, kCols);
    void* d_src = nullptr;
    float* d_im = nullptr;
    void* d_q_a = nullptr;
    void* d_hdr = nullptr;
    void* d_q_b = nullptr;

    if (cudaMalloc(&d_src, n * 2u) != cudaSuccess || cudaMalloc(&d_im, static_cast<size_t>(kCols) * 4u) != cudaSuccess ||
        cudaMalloc(&d_q_a, q_bytes) != cudaSuccess || cudaMalloc(&d_q_b, q_bytes) != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: cudaMalloc failed\n", tc.name);
        return 1;
    }
    cudaMemcpy(d_src, h_bf16.data(), n * 2u, cudaMemcpyHostToDevice);       // sync-ok: unit test
    cudaMemcpy(d_im, h_im.data(), static_cast<size_t>(kCols) * 4u, cudaMemcpyHostToDevice);  // sync-ok: unit test

    // 1. Option A: imatrix-weighted GPU quantizer
    int rc = moengine_gguf_quant::quantize_matrix_gpu(tc.ggml_type, d_src, 30, kRows, kCols, d_im, d_q_a, nullptr);
    cudaDeviceSynchronize();  // sync-ok: unit test
    if (rc != 0) {
        std::fprintf(stderr, "FAIL %s: Option A quantize_matrix_gpu rc=%d\n", tc.name, rc);
        return 1;
    }

    std::vector<uint8_t> h_q_a(q_bytes);
    cudaMemcpy(h_q_a.data(), d_q_a, q_bytes, cudaMemcpyDeviceToHost);  // sync-ok: unit test
    std::vector<float> h_deq_a(n, 0.0f);
    if (!moengine_gguf_gpu::dequant_matrix_cpu(tc.ggml_type, h_q_a.data(), q_bytes, kRows, kCols, h_deq_a.data())) {
        std::fprintf(stderr, "FAIL %s: dequant_matrix_cpu failed\n", tc.name);
        return 1;
    }

    double err_a2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(h_deq_a[i])) {
            std::fprintf(stderr, "FAIL %s: non-finite value in Option A\n", tc.name);
            return 1;
        }
        const double d = static_cast<double>(h_deq_a[i]) - static_cast<double>(h_f32[i]);
        err_a2 += d * d;
    }
    const double rel_a = std::sqrt(err_a2 / norm_ref2);

    // 2. Option B: extract verbatim headers from Option A blocks, then pack from BF16 + headers on GPU
    const int64_t be = moengine_gguf_quant::block_elems(tc.ggml_type);
    const size_t hb = moengine_gguf_quant::header_bytes_per_block(tc.ggml_type);
    const size_t hdr_bytes = static_cast<size_t>(kRows * (kCols / be)) * hb;
    std::vector<uint8_t> h_hdr(hdr_bytes);
    if (!moengine_gguf_quant::extract_headers_cpu(tc.ggml_type, h_q_a.data(), q_bytes, kRows, kCols, h_hdr.data(), hdr_bytes)) {
        std::fprintf(stderr, "FAIL %s: extract_headers_cpu failed\n", tc.name);
        return 1;
    }
    cudaMalloc(&d_hdr, hdr_bytes);
    cudaMemcpy(d_hdr, h_hdr.data(), hdr_bytes, cudaMemcpyHostToDevice);  // sync-ok: unit test
    rc = moengine_gguf_quant::pack_from_headers_gpu(tc.ggml_type, d_src, 30, kRows, kCols, d_hdr, d_q_b, nullptr);
    cudaDeviceSynchronize();  // sync-ok: unit test
    if (rc != 0) {
        std::fprintf(stderr, "FAIL %s: Option B pack_from_headers_gpu rc=%d\n", tc.name, rc);
        return 1;
    }

    std::vector<uint8_t> h_q_b(q_bytes);
    cudaMemcpy(h_q_b.data(), d_q_b, q_bytes, cudaMemcpyDeviceToHost);  // sync-ok: unit test
    std::vector<float> h_deq_b(n, 0.0f);
    moengine_gguf_gpu::dequant_matrix_cpu(tc.ggml_type, h_q_b.data(), q_bytes, kRows, kCols, h_deq_b.data());

    double diff_ab2 = 0.0;
    size_t exact_bytes = 0;
    for (size_t i = 0; i < q_bytes; ++i) {
        if (h_q_a[i] == h_q_b[i]) ++exact_bytes;
    }
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(h_deq_a[i]) - static_cast<double>(h_deq_b[i]);
        diff_ab2 += d * d;
    }
    const double rel_ab = std::sqrt(diff_ab2 / norm_ref2);

    cudaFree(d_src);
    cudaFree(d_im);
    cudaFree(d_q_a);
    cudaFree(d_hdr);
    cudaFree(d_q_b);

    std::printf("ok   %-6s optA_rel_rmse=%.4f (max=%.4f) optB_vs_optA_rel=%.6f byte_match=%.2f%%\n",
                tc.name, rel_a, tc.max_rel_rmse, rel_ab, 100.0 * static_cast<double>(exact_bytes) / static_cast<double>(q_bytes));
    if (rel_a > tc.max_rel_rmse || rel_ab > 1e-4) {
        std::fprintf(stderr, "FAIL %s: accuracy threshold exceeded\n", tc.name);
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
    const TypeCase cases[] = {
        {8,  "Q8_0",   0.010},
        {14, "Q6_K",   0.025},
        {13, "Q5_K",   0.045},
        {12, "Q4_K",   0.085},
        {11, "Q3_K",   0.180},
        {10, "Q2_K",   0.350},
        {23, "IQ4_XS", 0.095},
        {20, "IQ4_NL", 0.095},
    };
    for (const auto& tc : cases) {
        if (run_type_test(tc) != 0) return 1;
    }
    std::printf("plugin_gguf_derive_test: ok\n");
    return 0;
}
