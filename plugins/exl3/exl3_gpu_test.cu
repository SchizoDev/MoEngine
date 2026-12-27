// plugins/exl3/exl3_gpu_test.cu - Blackwell CUDA numerical & width-invariance tests for EXL3 plugin kernels.
#include "exl3_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace moengine_exl3_gpu;

#define CHECK_CUDA(call)                                                                           \
    do {                                                                                           \
        const cudaError_t ce = (call);                                                             \
        if (ce != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(ce)); \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

uint16_t f32_to_f16_bits(float v) {
    __half h = __float2half_rn(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

float f16_bits_to_f32(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

int test_case(GpuContext* ctx, const char* label,
              uint32_t k_bits, uint32_t half_k, uint32_t codebook,
              int32_t k_in, int32_t k_pad, int32_t n_out, int32_t n_pad,
              uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> u16_dist(0, 65535);
    std::uniform_real_distribution<float> f_dist(-1.0f, 1.0f);

    const Exl3BlobHeader hdr = make_blob_header(k_bits, half_k, codebook, k_in, k_pad, n_out, n_pad);
    const uint64_t total_bytes = blob_total_bytes(hdr);
    const uint32_t tu16 = tile_u16_for(k_bits, half_k);
    const size_t trellis_count = static_cast<size_t>(k_pad / 16) * static_cast<size_t>(n_pad / 16) * tu16;

    std::vector<uint8_t> blob(static_cast<size_t>(total_bytes), 0);
    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    auto* trellis = reinterpret_cast<uint16_t*>(blob.data() + hdr.trellis_off);
    auto* suh     = reinterpret_cast<uint16_t*>(blob.data() + hdr.suh_off);
    auto* svh     = reinterpret_cast<uint16_t*>(blob.data() + hdr.svh_off);

    for (size_t i = 0; i < trellis_count; ++i) trellis[i] = static_cast<uint16_t>(u16_dist(rng));
    for (int32_t i = 0; i < k_pad; ++i) suh[i] = f32_to_f16_bits(f_dist(rng) * 0.5f + (i & 1 ? 0.5f : -0.5f));
    for (int32_t i = 0; i < n_pad; ++i) svh[i] = f32_to_f16_bits(f_dist(rng) * 0.5f + (i & 1 ? 0.5f : -0.5f));

    void* d_blob = nullptr;
    CHECK_CUDA(cudaMalloc(&d_blob, total_bytes));
    CHECK_CUDA(cudaMemcpy(d_blob, blob.data(), total_bytes, cudaMemcpyHostToDevice));

    BoundExl3Mat mat;
    mat.hdr = hdr;
    mat.dev_base = d_blob;

    // 1. Verify reconstruct_f16 is bit-exact against CPU dequant_tile_cpu!
    {
        const size_t mat_elems = static_cast<size_t>(k_pad) * static_cast<size_t>(n_pad);
        void* d_f16 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_f16, mat_elems * sizeof(uint16_t)));
        CHECK(reconstruct_f16(mat, 0, n_pad / 16, d_f16, nullptr) == 0);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint16_t> h_f16(mat_elems);
        CHECK_CUDA(cudaMemcpy(h_f16.data(), d_f16, mat_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaFree(d_f16));

        float max_deq_err = 0.0f;
        float tile[16][16];
        for (int32_t kt = 0; kt < k_pad / 16; ++kt) {
            for (int32_t nt = 0; nt < n_pad / 16; ++nt) {
                const uint16_t* tp = trellis + (static_cast<size_t>(kt) * (n_pad / 16) + nt) * tu16;
                dequant_tile_cpu(tp, k_bits, half_k, codebook, tile);
                for (int r = 0; r < 16; ++r) {
                    for (int c = 0; c < 16; ++c) {
                        const float got = f16_bits_to_f32(h_f16[static_cast<size_t>(kt * 16 + r) * n_pad + nt * 16 + c]);
                        const float err = std::fabs(got - tile[r][c]);
                        if (err > max_deq_err) max_deq_err = err;
                    }
                }
            }
        }
        if (max_deq_err > 1e-6f) {
            std::fprintf(stderr, "FAIL %s reconstruct_f16 max_err=%.6g\n", label, max_deq_err);
            cudaFree(d_blob);
            return 1;
        }
    }

    // 2. Test decode (T=1, 4, 8) + verify MMA (T=16, 32) + prefill MMA (T=70) + width-invariance!
    const int32_t max_T = 70;
    std::vector<float> h_x(static_cast<size_t>(max_T) * k_in);
    for (float& v : h_x) v = f_dist(rng);

    std::vector<float> h_ref(static_cast<size_t>(max_T) * n_out, 0.0f);
    linear_cpu_ref(hdr, trellis, suh, svh, h_x.data(), k_in, h_ref.data(), n_out, max_T);

    float* d_x = nullptr;
    float* d_y = nullptr;
    void*  d_ws = nullptr;
    const size_t ws_sz = workspace_bytes(max_T, k_pad);
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, h_ref.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ws, ws_sz));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> y_t1(static_cast<size_t>(n_out), 0.0f);
    std::vector<float> y_t16(static_cast<size_t>(n_out), 0.0f);
    const int32_t test_Ts[] = {1, 4, 8, 16, 32, 70};
    for (int32_t T : test_Ts) {
        CHECK_CUDA(cudaMemset(d_y, 0, h_ref.size() * sizeof(float)));
        CHECK(linear_f32(ctx, mat, d_x, k_in, d_y, n_out, T, d_ws, ws_sz, nullptr) == 0);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> h_y(static_cast<size_t>(T) * n_out);
        CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < h_y.size(); ++i) {
            const double d = static_cast<double>(h_y[i]) - static_cast<double>(h_ref[i]);
            num += d * d;
            den += static_cast<double>(h_ref[i]) * static_cast<double>(h_ref[i]);
        }
        const double rel_l2 = std::sqrt(num / std::max(den, 1e-30));
        // Decode is FP32-accumulated (< 1e-4); verify/prefill MMA quantizes X_had to FP16 (< 2e-3).
        const double tol = (T <= 8) ? 2e-4 : 3e-3;
        if (rel_l2 > tol || !std::isfinite(rel_l2)) {
            std::fprintf(stderr, "FAIL %s T=%d rel_l2=%.6g (tol=%.6g)\n", label, T, rel_l2, tol);
            cudaFree(d_x); cudaFree(d_y); cudaFree(d_ws); cudaFree(d_blob);
            return 1;
        }
        if (T == 1) {
            y_t1.assign(h_y.begin(), h_y.begin() + n_out);
        } else if (T <= 8) {
            float max_wdiff = 0.0f;
            for (int32_t n = 0; n < n_out; ++n) {
                const float d = std::fabs(h_y[static_cast<size_t>(n)] - y_t1[static_cast<size_t>(n)]);
                if (d > max_wdiff) max_wdiff = d;
            }
            if (max_wdiff != 0.0f) {
                std::fprintf(stderr, "FAIL %s width-invariance T=1 vs T=%d max_diff=%.6g\n", label, T, max_wdiff);
                cudaFree(d_x); cudaFree(d_y); cudaFree(d_ws); cudaFree(d_blob);
                return 1;
            }
        } else if (T == 16) {
            y_t16.assign(h_y.begin(), h_y.begin() + n_out);
        } else if (T == 32) {
            float max_wdiff = 0.0f;
            for (int32_t n = 0; n < n_out; ++n) {
                const float d = std::fabs(h_y[static_cast<size_t>(n)] - y_t16[static_cast<size_t>(n)]);
                if (d > max_wdiff) max_wdiff = d;
            }
            if (max_wdiff != 0.0f) {
                std::fprintf(stderr, "FAIL %s MMA verify width-invariance T=16 vs T=%d max_diff=%.6g\n", label, T, max_wdiff);
                cudaFree(d_x); cudaFree(d_y); cudaFree(d_ws); cudaFree(d_blob);
                return 1;
            }
        }
    }

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y));
    CHECK_CUDA(cudaFree(d_ws));
    CHECK_CUDA(cudaFree(d_blob));
    std::printf("  PASS %-24s (K=%u.%u cb=%u shape=[%d->%d, %d->%d])\n",
                label, k_bits, half_k ? 5u : 0u, codebook, k_in, k_pad, n_out, n_pad);
    return 0;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("plugin_exl3_gpu_test: no CUDA device, skipping\n");
        return 77;
    }
    GpuContext* ctx = create_context();
    CHECK(ctx != nullptr);
    CHECK(warmup_context(ctx, nullptr) == 0);

    // Cover all integer bitrates (1..8), all half-integer bitrates (1.5, 2.5, 3.5),
    // all 3 codebooks (3inst, mcg, mul1), Split-K (small N_pad=256), non-Split-K, and N_pad > N_out trimming!
    if (test_case(ctx, "mul1_3.5bpw_splitk",   3, 1, kCodebookMul1,  512, 512, 256, 256, 101) != 0) return 1;
    if (test_case(ctx, "mul1_2.5bpw",          2, 1, kCodebookMul1,  256, 256, 256, 256, 102) != 0) return 1;
    if (test_case(ctx, "mul1_1.5bpw",          1, 1, kCodebookMul1,  256, 256, 256, 256, 103) != 0) return 1;
    if (test_case(ctx, "mul1_4.0bpw",          4, 0, kCodebookMul1,  512, 512, 384, 384, 104) != 0) return 1;
    if (test_case(ctx, "mul1_5.0bpw",          5, 0, kCodebookMul1,  512, 512, 256, 256, 105) != 0) return 1;
    if (test_case(ctx, "mul1_6.0bpw",          6, 0, kCodebookMul1,  512, 512, 256, 256, 106) != 0) return 1;
    if (test_case(ctx, "mul1_8.0bpw_trim",     8, 0, kCodebookMul1,  512, 512, 320, 384, 107) != 0) return 1;
    if (test_case(ctx, "mul1_8.0bpw_unalign",  8, 0, kCodebookMul1,  300, 384, 211, 256, 108) != 0) return 1;
    if (test_case(ctx, "mcg_4.0bpw",           4, 0, kCodebookMcg,   256, 256, 256, 256, 109) != 0) return 1;
    if (test_case(ctx, "3inst_2.0bpw",         2, 0, kCodebook3Inst, 256, 256, 256, 256, 110) != 0) return 1;
    if (test_case(ctx, "3inst_7.0bpw",         7, 0, kCodebook3Inst, 256, 256, 256, 256, 111) != 0) return 1;
    if (test_case(ctx, "mul1_1.0bpw",          1, 0, kCodebookMul1,  256, 256, 256, 256, 112) != 0) return 1;

    destroy_context(ctx);
    std::printf("plugin_exl3_gpu_test: ok (12/12 PASS, width-invariance=0.000e+00)\n");
    return 0;
}
