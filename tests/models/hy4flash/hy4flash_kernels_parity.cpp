// tests/models/hy4flash/hy4flash_kernels_parity.cpp - GPU kernel numerical parity tests for Hy4.1-flash
// (RMSNorm, interleaved MRoPE + KV write, Compressed Indexer >2048 topk, Absorbed MLA w/ learnable sinks, Engram combine).
#include "models/hy4flash/kernels/hy4_kernels.hpp"
#include "moengine/kernels/mhc.hpp"
#include "moengine/kernels/router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace moengine::models::hy4flash::kernels;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        if (!(c)) {                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float bf16_round(float f) { return bf16_to_f32(f32_to_bf16(f)); }

void test_rms_norm() {
    constexpr int T = 4, D = 512;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> hx(T * D), hout(T * D), href(T * D);
    std::vector<uint16_t> hw(D);
    for (float& v : hx) v = dist(rng);
    for (uint16_t& h : hw) h = f32_to_bf16(dist(rng));

    const float eps = 1e-5f;
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int i = 0; i < D; ++i) ss += static_cast<double>(hx[t * D + i]) * hx[t * D + i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + eps);
        for (int i = 0; i < D; ++i) {
            href[t * D + i] = bf16_round(bf16_round(hx[t * D + i] * inv) * bf16_to_f32(hw[i]));
        }
    }

    float *dx = nullptr, *dout = nullptr;
    uint16_t* dw = nullptr;
    cudaMalloc(&dx, hx.size() * sizeof(float));
    cudaMalloc(&dout, hout.size() * sizeof(float));
    cudaMalloc(&dw, hw.size() * sizeof(uint16_t));
    cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    hy4_rms_norm_bf16w(dx, dw, dout, T, D, eps, nullptr);
    cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (size_t i = 0; i < hout.size(); ++i) max_err = std::max(max_err, std::fabs(hout[i] - href[i]));
    CHECK(max_err <= 2e-2f, "hy4_rms_norm_bf16w max_err=%g", max_err);
    cudaFree(dx);
    cudaFree(dout);
    cudaFree(dw);
}

void test_mla_attend_with_sinks() {
    // Compare single-block AND split-K absorbed MLA attention with learnable sinks against exact FP64 CPU reference.
    constexpr int T = 2, H = 8, L = 512, R = 64, KDIM = L + R, NKEYS = 200;
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 0.35f);

    std::vector<float> hq(T * H * KDIM);
    std::vector<uint16_t> hkv(NKEYS * KDIM);
    std::vector<float> hsinks(H);
    for (float& v : hq) v = dist(rng);
    for (uint16_t& h : hkv) h = f32_to_bf16(dist(rng));
    for (int h = 0; h < H; ++h) hsinks[h] = -0.5f + 0.25f * h;

    const float scale = 1.0f / std::sqrt(256.0f);
    std::vector<float> href(H * T * L, 0.0f);
    for (int t = 0; t < T; ++t) {
        const int pos = (NKEYS - T) + t;
        const int cnt = pos + 1;
        for (int h = 0; h < H; ++h) {
            std::vector<double> logits(cnt + 1);
            double mx = hsinks[h];
            for (int k = 0; k < cnt; ++k) {
                double dot = 0.0;
                for (int d = 0; d < KDIM; ++d) {
                    dot += static_cast<double>(hq[(t * H + h) * KDIM + d]) * bf16_to_f32(hkv[k * KDIM + d]);
                }
                logits[k] = dot * scale;
                mx = std::max(mx, logits[k]);
            }
            logits[cnt] = hsinks[h];
            double denom = std::exp(logits[cnt] - mx);
            for (int k = 0; k < cnt; ++k) denom += std::exp(logits[k] - mx);
            for (int d = 0; d < L; ++d) {
                double acc = 0.0;
                for (int k = 0; k < cnt; ++k) {
                    const double p = std::exp(logits[k] - mx) / denom;
                    acc += p * bf16_to_f32(hkv[k * KDIM + d]);
                }
                href[(h * T + t) * L + d] = static_cast<float>(acc);
            }
        }
    }

    float *dq = nullptr, *dsinks = nullptr, *dout = nullptr, *dscratch = nullptr;
    uint16_t* dkv = nullptr;
    cudaMalloc(&dq, hq.size() * sizeof(float));
    cudaMalloc(&dkv, hkv.size() * sizeof(uint16_t));
    cudaMalloc(&dsinks, hsinks.size() * sizeof(float));
    cudaMalloc(&dout, href.size() * sizeof(float));
    cudaMalloc(&dscratch, hy4_mla_splitk_workspace_floats(16, H, L) * sizeof(float));
    cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dkv, hkv.data(), hkv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dsinks, hsinks.data(), hsinks.size() * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<float> hout_single(href.size()), hout_split(href.size());
    // SWA mode with window=512 > NKEYS tests exact causal 0..pos with sink
    hy4_mla_attend(dq, dkv, dsinks, nullptr, nullptr, dout, nullptr, T, NKEYS - T, 512, 512, H, L, R, 0, scale, nullptr);
    cudaMemcpy(hout_single.data(), dout, hout_single.size() * sizeof(float), cudaMemcpyDeviceToHost);

    hy4_mla_attend(dq, dkv, dsinks, nullptr, nullptr, dout, dscratch, T, NKEYS - T, 512, 512, H, L, R, 0, scale, nullptr);
    cudaMemcpy(hout_split.data(), dout, hout_split.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float err_single = 0.0f, err_split = 0.0f;
    for (size_t i = 0; i < href.size(); ++i) {
        err_single = std::max(err_single, std::fabs(hout_single[i] - href[i]));
        err_split = std::max(err_split, std::fabs(hout_split[i] - href[i]));
    }
    CHECK(err_single < 1e-4f, "hy4_mla_attend single max_err=%g", err_single);
    CHECK(err_split < 1e-4f, "hy4_mla_attend split-K max_err=%g", err_split);

    cudaFree(dq);
    cudaFree(dkv);
    cudaFree(dsinks);
    cudaFree(dout);
    cudaFree(dscratch);
}

void test_mla_attend_warp_prompt() {
    // T >= 256 takes the warp-per-(t, head) prompt attention path: verify both SWA (causal window) and sparse top-k
    // selections against an exact FP64 CPU reference.
    constexpr int T = 260, H = 4, L = 512, R = 64, KDIM = L + R, NKEYS = 300, STRIDE = 8;
    std::mt19937 rng(23);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    std::vector<float> hq(T * H * KDIM);
    std::vector<uint16_t> hkv(NKEYS * KDIM);
    std::vector<float> hsinks(H);
    for (float& v : hq) v = dist(rng);
    for (uint16_t& h : hkv) h = f32_to_bf16(dist(rng));
    for (int h = 0; h < H; ++h) hsinks[h] = -0.25f + 0.1f * h;

    const float scale = 1.0f / std::sqrt(256.0f);
    const int pos0 = NKEYS - T;
    const int window = 512;
    // Sparse selections: per-row variable count, padded with -1.
    std::vector<int32_t> hidx(T * STRIDE, -1);
    std::vector<int32_t> hcnt(T, 0);
    for (int t = 0; t < T; ++t) {
        const int cnt = 3 + (t % 5);
        hcnt[t] = cnt;
        for (int k = 0; k < cnt; ++k) hidx[t * STRIDE + k] = (t * 7 + k * 13) % (pos0 + t + 1);
    }

    auto reference = [&](bool sparse, std::vector<float>& href) {
        href.assign(H * T * L, 0.0f);
        for (int t = 0; t < T; ++t) {
            const int pos = pos0 + t;
            const int cnt = sparse ? hcnt[t] : (pos + 1);
            for (int h = 0; h < H; ++h) {
                std::vector<double> logits(cnt);
                double mx = hsinks[h];
                for (int k = 0; k < cnt; ++k) {
                    const int kp = sparse ? hidx[t * STRIDE + k] : k;
                    double dot = 0.0;
                    for (int d = 0; d < KDIM; ++d)
                        dot += static_cast<double>(hq[(t * H + h) * KDIM + d]) * bf16_to_f32(hkv[kp * KDIM + d]);
                    logits[k] = dot * scale;
                    mx = std::max(mx, logits[k]);
                }
                double denom = std::exp(hsinks[h] - mx);
                for (int k = 0; k < cnt; ++k) denom += std::exp(logits[k] - mx);
                for (int d = 0; d < L; ++d) {
                    double acc = 0.0;
                    for (int k = 0; k < cnt; ++k) {
                        const int kp = sparse ? hidx[t * STRIDE + k] : k;
                        acc += std::exp(logits[k] - mx) / denom * bf16_to_f32(hkv[kp * KDIM + d]);
                    }
                    href[(h * T + t) * L + d] = static_cast<float>(acc);
                }
            }
        }
    };

    float *dq = nullptr, *dsinks = nullptr, *dout = nullptr;
    uint16_t* dkv = nullptr;
    int32_t *didx = nullptr, *dcnt = nullptr;
    cudaMalloc(&dq, hq.size() * sizeof(float));
    cudaMalloc(&dkv, hkv.size() * sizeof(uint16_t));
    cudaMalloc(&dsinks, hsinks.size() * sizeof(float));
    cudaMalloc(&dout, H * T * L * sizeof(float));
    cudaMalloc(&didx, hidx.size() * sizeof(int32_t));
    cudaMalloc(&dcnt, hcnt.size() * sizeof(int32_t));
    cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dkv, hkv.data(), hkv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dsinks, hsinks.data(), hsinks.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(didx, hidx.data(), hidx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dcnt, hcnt.data(), hcnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    std::vector<float> href, hout(H * T * L);
    reference(false, href);
    hy4_mla_attend(dq, dkv, dsinks, nullptr, nullptr, dout, nullptr, T, pos0, window, NKEYS, H, L, R, 0, scale, nullptr);
    cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float err_swa = 0.0f;
    for (size_t i = 0; i < hout.size(); ++i) err_swa = std::max(err_swa, std::fabs(hout[i] - href[i]));
    CHECK(err_swa < 1e-4f, "hy4_mla_attend warp SWA max_err=%g", err_swa);

    reference(true, href);
    hy4_mla_attend(dq, dkv, dsinks, didx, dcnt, dout, nullptr, T, pos0, 0, 0, H, L, R, STRIDE, scale, nullptr);
    cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float err_sparse = 0.0f;
    for (size_t i = 0; i < hout.size(); ++i) err_sparse = std::max(err_sparse, std::fabs(hout[i] - href[i]));
    CHECK(err_sparse < 1e-4f, "hy4_mla_attend warp sparse max_err=%g", err_sparse);

    cudaFree(dq);
    cudaFree(dkv);
    cudaFree(dsinks);
    cudaFree(dout);
    cudaFree(didx);
    cudaFree(dcnt);
}

void test_mla_attend_tc_prompt() {
    // T >= 256 with n_heads % 32 == 0 takes Blackwell sm_120 BF16->FP32 Tensor Core FlashAttention:
    // verify both SWA (64 heads, ring wrap) and Sparse (32 heads, variable top-k with -1 padding and 0-key row)
    // against an exact FP64 CPU reference.
    constexpr int T = 260, L = 512, R = 64, KDIM = L + R;
    std::mt19937 rng(41);
    std::normal_distribution<float> dist(0.0f, 0.35f);
    const float scale = 1.0f / std::sqrt(256.0f);

    // 1. SWA: 64 heads, sliding window 70, ring buffer size 96 (forces wraparound).
    {
        constexpr int H = 64, WIN = 70, RING = 96, POS0 = 40;
        std::vector<float> hq(static_cast<size_t>(T) * H * KDIM);
        std::vector<uint16_t> hkv(static_cast<size_t>(RING) * KDIM);
        std::vector<float> hsinks(H);
        for (float& v : hq) v = dist(rng);
        for (uint16_t& h : hkv) h = f32_to_bf16(dist(rng));
        for (int h = 0; h < H; ++h) hsinks[h] = -0.3f + 0.01f * h;

        float *dq = nullptr, *dsinks = nullptr, *dout = nullptr;
        uint16_t* dkv = nullptr;
        cudaMalloc(&dq, hq.size() * sizeof(float));
        cudaMalloc(&dkv, hkv.size() * sizeof(uint16_t));
        cudaMalloc(&dsinks, hsinks.size() * sizeof(float));
        cudaMalloc(&dout, static_cast<size_t>(H) * T * L * sizeof(float));
        cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dkv, hkv.data(), hkv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dsinks, hsinks.data(), hsinks.size() * sizeof(float), cudaMemcpyHostToDevice);

        hy4_mla_attend(dq, dkv, dsinks, nullptr, nullptr, dout, nullptr, T, POS0, WIN, RING, H, L, R, 0, scale, nullptr);
        std::vector<float> hout(static_cast<size_t>(H) * T * L);
        cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost);

        int non_finite = 0;
        for (float v : hout)
            if (!std::isfinite(v)) ++non_finite;
        CHECK(non_finite == 0, "hy4_mla_attend TC SWA non_finite=%d", non_finite);

        // Spot-check representative rows (first, ring-wrap boundary, middle, last) across all 64 heads vs FP64 ref.
        float max_abs = 0.0f;
        const int check_rows[] = {0, 1, 55, 56, 128, T - 2, T - 1};
        for (int t : check_rows) {
            const int pos = POS0 + t;
            const int wstart = std::max(0, pos - WIN + 1);
            const int cnt = pos - wstart + 1;
            for (int h = 0; h < H; ++h) {
                std::vector<double> logits(cnt);
                double mx = hsinks[h];
                for (int k = 0; k < cnt; ++k) {
                    const int slot = (wstart + k) % RING;
                    double dot = 0.0;
                    for (int d = 0; d < KDIM; ++d)
                        dot += static_cast<double>(hq[(static_cast<size_t>(t) * H + h) * KDIM + d]) *
                               bf16_to_f32(hkv[static_cast<size_t>(slot) * KDIM + d]);
                    logits[k] = dot * scale;
                    mx = std::max(mx, logits[k]);
                }
                double denom = std::exp(hsinks[h] - mx);
                for (int k = 0; k < cnt; ++k) denom += std::exp(logits[k] - mx);
                for (int d = 0; d < L; ++d) {
                    double acc = 0.0;
                    for (int k = 0; k < cnt; ++k) {
                        const int slot = (wstart + k) % RING;
                        acc += std::exp(logits[k] - mx) / denom * bf16_to_f32(hkv[static_cast<size_t>(slot) * KDIM + d]);
                    }
                    max_abs = std::max(max_abs, std::fabs(hout[(static_cast<size_t>(h) * T + t) * L + d] -
                                                          static_cast<float>(acc)));
                }
            }
        }
        std::printf("hy4_mla_attend TC SWA (64h, ring wrap) max_abs=%g non_finite=%d\n", max_abs, non_finite);
        CHECK(max_abs < 3e-3f, "hy4_mla_attend TC SWA max_abs=%g", max_abs);

        cudaFree(dq);
        cudaFree(dkv);
        cudaFree(dsinks);
        cudaFree(dout);
    }

    // 2. Sparse: 32 heads, variable top-k including 0 keys, non-multiple of 32, >64 keys, and interior -1 holes.
    {
        constexpr int H = 32, NKEYS = 300, STRIDE = 80, POS0 = 40;
        std::vector<float> hq(static_cast<size_t>(T) * H * KDIM);
        std::vector<uint16_t> hkv(static_cast<size_t>(NKEYS) * KDIM);
        std::vector<float> hsinks(H);
        for (float& v : hq) v = dist(rng);
        for (uint16_t& h : hkv) h = f32_to_bf16(dist(rng));
        for (int h = 0; h < H; ++h) hsinks[h] = -0.2f + 0.02f * h;

        std::vector<int32_t> hidx(static_cast<size_t>(T) * STRIDE, -1);
        std::vector<int32_t> hcnt(T, 0);
        for (int t = 0; t < T; ++t) {
            int cnt = (t == 0) ? 0 : (t == 1 ? 1 : (t == 2 ? 32 : (t == 3 ? 67 : (5 + (t % 70)))));
            hcnt[t] = cnt;
            for (int k = 0; k < cnt; ++k) {
                if (t == 3 && (k == 10 || k == 45)) {
                    hidx[static_cast<size_t>(t) * STRIDE + k] = -1;  // interior hole
                } else {
                    hidx[static_cast<size_t>(t) * STRIDE + k] = (t * 11 + k * 17) % (POS0 + t + 1);
                }
            }
        }

        float *dq = nullptr, *dsinks = nullptr, *dout = nullptr;
        uint16_t* dkv = nullptr;
        int32_t *didx = nullptr, *dcnt = nullptr;
        cudaMalloc(&dq, hq.size() * sizeof(float));
        cudaMalloc(&dkv, hkv.size() * sizeof(uint16_t));
        cudaMalloc(&dsinks, hsinks.size() * sizeof(float));
        cudaMalloc(&dout, static_cast<size_t>(H) * T * L * sizeof(float));
        cudaMalloc(&didx, hidx.size() * sizeof(int32_t));
        cudaMalloc(&dcnt, hcnt.size() * sizeof(int32_t));
        cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dkv, hkv.data(), hkv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dsinks, hsinks.data(), hsinks.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(didx, hidx.data(), hidx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dcnt, hcnt.data(), hcnt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

        hy4_mla_attend(dq, dkv, dsinks, didx, dcnt, dout, nullptr, T, POS0, 0, 0, H, L, R, STRIDE, scale, nullptr);
        std::vector<float> hout(static_cast<size_t>(H) * T * L);
        cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost);

        int non_finite = 0;
        for (float v : hout)
            if (!std::isfinite(v)) ++non_finite;
        CHECK(non_finite == 0, "hy4_mla_attend TC sparse non_finite=%d", non_finite);

        float max_abs = 0.0f;
        const int check_rows[] = {0, 1, 2, 3, 64, 150, T - 1};
        for (int t : check_rows) {
            const int cnt = hcnt[t];
            for (int h = 0; h < H; ++h) {
                std::vector<double> logits(cnt, -1e30);
                double mx = hsinks[h];
                for (int k = 0; k < cnt; ++k) {
                    const int kp = hidx[static_cast<size_t>(t) * STRIDE + k];
                    if (kp < 0) continue;
                    double dot = 0.0;
                    for (int d = 0; d < KDIM; ++d)
                        dot += static_cast<double>(hq[(static_cast<size_t>(t) * H + h) * KDIM + d]) *
                               bf16_to_f32(hkv[static_cast<size_t>(kp) * KDIM + d]);
                    logits[k] = dot * scale;
                    mx = std::max(mx, logits[k]);
                }
                double denom = std::exp(hsinks[h] - mx);
                for (int k = 0; k < cnt; ++k)
                    if (hidx[static_cast<size_t>(t) * STRIDE + k] >= 0) denom += std::exp(logits[k] - mx);
                for (int d = 0; d < L; ++d) {
                    double acc = 0.0;
                    for (int k = 0; k < cnt; ++k) {
                        const int kp = hidx[static_cast<size_t>(t) * STRIDE + k];
                        if (kp < 0) continue;
                        acc += std::exp(logits[k] - mx) / denom * bf16_to_f32(hkv[static_cast<size_t>(kp) * KDIM + d]);
                    }
                    max_abs = std::max(max_abs, std::fabs(hout[(static_cast<size_t>(h) * T + t) * L + d] -
                                                          static_cast<float>(acc)));
                }
            }
        }
        std::printf("hy4_mla_attend TC sparse (32h, holes+0-key) max_abs=%g non_finite=%d\n", max_abs, non_finite);
        CHECK(max_abs < 3e-3f, "hy4_mla_attend TC sparse max_abs=%g", max_abs);

        cudaFree(dq);
        cudaFree(dkv);
        cudaFree(dsinks);
        cudaFree(dout);
        cudaFree(didx);
        cudaFree(dcnt);
    }
}

void test_engram_combine() {
    constexpr int T = 2, HC = 4, H = 256;
    std::mt19937 rng(19);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> hkv(T * (HC + 1) * H), hst(T * HC * H), href;
    std::vector<uint16_t> hnk(HC * H), hnq(HC * H), hpg(H), hhcs(HC * H);
    std::vector<uint8_t> hmask = {1, 0};  // token 1 masked -> must be untouched

    for (float& v : hkv) v = dist(rng);
    for (float& v : hst) v = dist(rng);
    for (uint16_t& h : hnk) h = f32_to_bf16(0.5f + 0.1f * dist(rng));
    for (uint16_t& h : hnq) h = f32_to_bf16(0.5f + 0.1f * dist(rng));
    for (uint16_t& h : hpg) h = f32_to_bf16(1.0f + 0.1f * dist(rng));
    for (uint16_t& h : hhcs) h = f32_to_bf16(0.02f * dist(rng));

    href = hst;
    constexpr float kBf16Eps = 0.0078125f;
    for (int t = 0; t < T; ++t) {
        if (hmask[t] == 0) continue;
        float gates[HC];
        for (int c = 0; c < HC; ++c) {
            double ssk = 0.0, ssq = 0.0;
            for (int i = 0; i < H; ++i) {
                const float kv = hkv[(t * (HC + 1) + c) * H + i];
                const float qv = hst[(t * HC + c) * H + i];
                ssk += kv * kv;
                ssq += qv * qv;
            }
            const float ik = 1.0f / std::sqrt(static_cast<float>(ssk / H) + kBf16Eps);
            const float iq = 1.0f / std::sqrt(static_cast<float>(ssq / H) + kBf16Eps);
            double dot = 0.0;
            for (int i = 0; i < H; ++i) {
                const float nk = hkv[(t * (HC + 1) + c) * H + i] * ik * bf16_to_f32(hnk[c * H + i]);
                const float nq = hst[(t * HC + c) * H + i] * iq * bf16_to_f32(hnq[c * H + i]);
                dot += nk * nq;
            }
            const float logit = static_cast<float>(dot) / std::sqrt(static_cast<float>(H));
            const float sgn = logit > 0.f ? 1.f : (logit < 0.f ? -1.f : 0.f);
            gates[c] = 1.0f / (1.0f + std::exp(-(std::sqrt(std::max(std::fabs(logit), 1e-6f)) * sgn)));
        }
        double ssv = 0.0;
        for (int i = 0; i < H; ++i) {
            const float vv = hkv[(t * (HC + 1) + HC) * H + i];
            ssv += vv * vv;
        }
        const float iv = 1.0f / std::sqrt(static_cast<float>(ssv / H) + FLT_EPSILON);
        for (int i = 0; i < H; ++i) {
            const float sig = bf16_to_f32(hpg[i]) * hkv[(t * (HC + 1) + HC) * H + i] * iv;
            for (int c = 0; c < HC; ++c) {
                href[(t * HC + c) * H + i] += bf16_round((gates[c] + bf16_to_f32(hhcs[c * H + i])) * sig);
            }
        }
    }

    float *dkv = nullptr, *dst = nullptr;
    uint16_t *dnk = nullptr, *dnq = nullptr, *dpg = nullptr, *dhcs = nullptr;
    uint8_t* dmask = nullptr;
    cudaMalloc(&dkv, hkv.size() * sizeof(float));
    cudaMalloc(&dst, hst.size() * sizeof(float));
    cudaMalloc(&dnk, hnk.size() * sizeof(uint16_t));
    cudaMalloc(&dnq, hnq.size() * sizeof(uint16_t));
    cudaMalloc(&dpg, hpg.size() * sizeof(uint16_t));
    cudaMalloc(&dhcs, hhcs.size() * sizeof(uint16_t));
    cudaMalloc(&dmask, hmask.size());
    cudaMemcpy(dkv, hkv.data(), hkv.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dst, hst.data(), hst.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dnk, hnk.data(), hnk.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dnq, hnq.data(), hnq.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dpg, hpg.data(), hpg.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dhcs, hhcs.data(), hhcs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dmask, hmask.data(), hmask.size(), cudaMemcpyHostToDevice);

    hy4_engram_combine_add(dkv, dst, dnk, dnq, dpg, dhcs, dmask, T, HC, H, nullptr);
    std::vector<float> hout(hst.size());
    cudaMemcpy(hout.data(), dst, hout.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (size_t i = 0; i < hout.size(); ++i) max_err = std::max(max_err, std::fabs(hout[i] - href[i]));
    CHECK(max_err <= 2e-2f, "hy4_engram_combine_add max_err=%g", max_err);
    // Masked token 1 must be bit-exact unchanged
    for (int i = HC * H; i < 2 * HC * H; ++i) {
        CHECK(hout[static_cast<size_t>(i)] == hst[static_cast<size_t>(i)], "masked token mutated at %d", i);
    }

    cudaFree(dkv);
    cudaFree(dst);
    cudaFree(dnk);
    cudaFree(dnq);
    cudaFree(dpg);
    cudaFree(dhcs);
    cudaFree(dmask);
}

void test_indexpool_long_ctx() {
    // Verify compressed indexer selection past index_topk (2048): 600 groups (2400 tokens), query at pos 2399.
    constexpr int N_GRP = 600, POS = 2399, T = 1, NH = 16, D = 128, G_TOPK = 512, TOPK = 2048;
    std::mt19937 rng(99);
    std::normal_distribution<float> dist(0.0f, 0.2f);
    std::vector<float> hq(T * NH * D), hhw(T * NH);
    std::vector<uint16_t> hk(N_GRP * D);
    for (float& v : hq) v = dist(rng);
    for (float& v : hhw) v = std::fabs(dist(rng)) + 0.05f;
    for (uint16_t& h : hk) h = f32_to_bf16(dist(rng));

    // Plant 10 strongly matching groups to guarantee they appear in top-511
    for (int g : {5, 17, 100, 250, 333, 400, 450, 500, 550, 598}) {
        for (int d = 0; d < D; ++d) hk[g * D + d] = f32_to_bf16(hq[d] * 5.0f);
    }

    float *dq = nullptr, *dhw = nullptr, *dscores = nullptr;
    uint16_t* dk = nullptr;
    int32_t *didx = nullptr, *dcnt = nullptr;
    cudaMalloc(&dq, hq.size() * sizeof(float));
    cudaMalloc(&dhw, hhw.size() * sizeof(float));
    cudaMalloc(&dk, hk.size() * sizeof(uint16_t));
    cudaMalloc(&dscores, T * N_GRP * sizeof(float));
    cudaMalloc(&didx, T * TOPK * sizeof(int32_t));
    cudaMalloc(&dcnt, T * sizeof(int32_t));
    cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dhw, hhw.data(), hhw.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    hy4_indexpool_select(dq, dhw, dk, dscores, didx, dcnt, T, POS, N_GRP, NH, D, G_TOPK, TOPK, nullptr);
    int32_t hcnt = 0;
    std::vector<int32_t> hidx(TOPK);
    cudaMemcpy(&hcnt, dcnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(hidx.data(), didx, TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost);

    CHECK(hcnt == 511 * 4 + 4, "expected 2048 selected tokens, got %d", hcnt);
    for (int i = 1; i < hcnt; ++i) {
        CHECK(hidx[i] > hidx[i - 1], "selected indices strictly ascending at %d (%d <= %d)", i, hidx[i], hidx[i - 1]);
    }
    // Own group (599 -> tokens 2396..2399) must be at the end
    CHECK(hidx[hcnt - 1] == 2399 && hidx[hcnt - 4] == 2396, "own group tokens present");
    // Planted group 100 (tokens 400..403) must be selected
    CHECK(std::binary_search(hidx.begin(), hidx.begin() + hcnt, 400), "planted group 100 selected");

    cudaFree(dq);
    cudaFree(dhw);
    cudaFree(dk);
    cudaFree(dscores);
    cudaFree(didx);
    cudaFree(dcnt);
}

void test_dfly_kernels() {
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // 1. hy4_embed_gather_f32
    {
        constexpr int V = 32, D = 16, T = 3;
        std::vector<uint16_t> tab(V * D);
        for (auto& h : tab) h = f32_to_bf16(dist(rng));
        const int32_t toks[T] = {3, 0, 31};
        uint16_t* dtab = nullptr;
        int32_t* dtok = nullptr;
        float* dout = nullptr;
        cudaMalloc(&dtab, tab.size() * sizeof(uint16_t));
        cudaMalloc(&dtok, sizeof(toks));
        cudaMalloc(&dout, T * D * sizeof(float));
        cudaMemcpy(dtab, tab.data(), tab.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, toks, sizeof(toks), cudaMemcpyHostToDevice);
        hy4_embed_gather_f32(dtab, dtok, dout, T, D, V, nullptr);
        std::vector<float> hout(T * D);
        cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float max_err = 0.0f;
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < D; ++d)
                max_err = std::max(max_err, std::fabs(hout[t * D + d] - bf16_to_f32(tab[toks[t] * D + d])));
        CHECK(max_err == 0.0f, "hy4_embed_gather_f32 max_err=%g", max_err);
        cudaFree(dtab); cudaFree(dtok); cudaFree(dout);
    }

    // 2. hy4_dfly_fuse012 + hy4_dfly_scale_f32
    {
        constexpr int W = 4, H = 32;
        std::vector<float> blk(W * H), fused(H), href(W * H);
        std::vector<uint16_t> g0(H), g1(H), g2(H);
        for (float& v : blk) v = dist(rng);
        href = blk;
        for (float& v : fused) v = dist(rng);
        for (int i = 0; i < H; ++i) {
            g0[i] = f32_to_bf16(dist(rng));
            g1[i] = f32_to_bf16(dist(rng));
            g2[i] = f32_to_bf16(dist(rng));
        }
        for (int i = 0; i < H; ++i) {
            href[i] = std::fma(bf16_to_f32(g0[i]), fused[i], href[i]);
            href[H + i] = std::fma(bf16_to_f32(g1[i]), fused[i], href[H + i]);
            href[2 * H + i] = std::fma(bf16_to_f32(g2[i]), fused[i], href[2 * H + i]);
        }
        float* dblk = nullptr; float* dfused = nullptr;
        uint16_t *dg0 = nullptr, *dg1 = nullptr, *dg2 = nullptr;
        cudaMalloc(&dblk, blk.size() * sizeof(float));
        cudaMalloc(&dfused, fused.size() * sizeof(float));
        cudaMalloc(&dg0, H * sizeof(uint16_t)); cudaMalloc(&dg1, H * sizeof(uint16_t)); cudaMalloc(&dg2, H * sizeof(uint16_t));
        cudaMemcpy(dblk, blk.data(), blk.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dfused, fused.data(), fused.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dg0, g0.data(), H * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dg1, g1.data(), H * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dg2, g2.data(), H * sizeof(uint16_t), cudaMemcpyHostToDevice);
        hy4_dfly_fuse012(dblk, dfused, dg0, dg1, dg2, W, H, nullptr);
        std::vector<float> hblk(W * H);
        cudaMemcpy(hblk.data(), dblk, hblk.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float max_err = 0.0f;
        for (size_t i = 0; i < hblk.size(); ++i) max_err = std::max(max_err, std::fabs(hblk[i] - href[i]));
        CHECK(max_err < 1e-6f, "hy4_dfly_fuse012 max_err=%g", max_err);
        cudaFree(dblk); cudaFree(dfused); cudaFree(dg0); cudaFree(dg1); cudaFree(dg2);
    }
    {
        const float scale[3] = {0.5f, 0.25f, 2.0f};
        std::vector<float> v = {1.f, -2.f, 3.f, 4.f};
        float* dv = nullptr; float* ds = nullptr;
        cudaMalloc(&dv, v.size() * sizeof(float)); cudaMalloc(&ds, sizeof(scale));
        cudaMemcpy(dv, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(ds, scale, sizeof(scale), cudaMemcpyHostToDevice);
        hy4_dfly_scale_f32(dv, ds, 2, 4, nullptr);
        cudaMemcpy(v.data(), dv, v.size() * sizeof(float), cudaMemcpyDeviceToHost);
        CHECK(v[0] == 2.f && v[1] == -4.f && v[2] == 6.f && v[3] == 8.f, "hy4_dfly_scale_f32");
        cudaFree(dv); cudaFree(ds);
    }

    // 3. hy4_dfly_build_sparse_indices
    {
        constexpr int W = 4, POS = 10, MAXK = 128;
        std::vector<int32_t> at(MAXK, -1);
        for (int i = 0; i < 10; ++i) at[i] = i;
        int32_t cnt = 10;
        int32_t *dat = nullptr, *dcnt = nullptr, *dout = nullptr, *docnt = nullptr;
        cudaMalloc(&dat, MAXK * sizeof(int32_t)); cudaMalloc(&dcnt, sizeof(int32_t));
        cudaMalloc(&dout, W * MAXK * sizeof(int32_t)); cudaMalloc(&docnt, W * sizeof(int32_t));
        cudaMemcpy(dat, at.data(), MAXK * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dcnt, &cnt, sizeof(int32_t), cudaMemcpyHostToDevice);
        hy4_dfly_build_sparse_indices(dat, dcnt, dout, docnt, W, POS, MAXK, nullptr);
        std::vector<int32_t> out(W * MAXK), ocount(W);
        cudaMemcpy(out.data(), dout, out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(ocount.data(), docnt, W * sizeof(int32_t), cudaMemcpyDeviceToHost);
        for (int s = 0; s < W; ++s) {
            CHECK(ocount[s] == 10 + s + 1, "build_sparse_indices count s=%d got %d", s, ocount[s]);
            for (int i = 0; i < 10; ++i) CHECK(out[s * MAXK + i] == i, "history s=%d i=%d", s, i);
            for (int i = 0; i <= s; ++i) CHECK(out[s * MAXK + 10 + i] == POS + i, "block s=%d i=%d", s, i);
        }
        cudaFree(dat); cudaFree(dcnt); cudaFree(dout); cudaFree(docnt);
    }

    // 4. hy4_dfly_confidence + hy4_dfly_argmax_f32
    {
        constexpr int H = 32, R = 8;
        std::vector<float> h(H), low(R), w(H + R), bias(1);
        for (float& v : h) v = dist(rng);
        for (float& v : low) v = dist(rng);
        for (float& v : w) v = dist(rng);
        bias[0] = 0.25f;
        double dot = 0.0;
        for (int i = 0; i < H; ++i) dot += (double) h[i] * w[i];
        for (int i = 0; i < R; ++i) dot += (double) low[i] * w[H + i];
        const float ref = 1.0f / (1.0f + std::exp(-(float) (dot + bias[0])));
        float *dh = nullptr, *dl = nullptr, *dw = nullptr, *db = nullptr, *do_ = nullptr;
        cudaMalloc(&dh, H * sizeof(float)); cudaMalloc(&dl, R * sizeof(float));
        cudaMalloc(&dw, (H + R) * sizeof(float)); cudaMalloc(&db, sizeof(float));
        cudaMalloc(&do_, 7 * sizeof(float));
        cudaMemcpy(dh, h.data(), H * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dl, low.data(), R * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dw, w.data(), (H + R) * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(db, bias.data(), sizeof(float), cudaMemcpyHostToDevice);
        hy4_dfly_confidence(dh, dl, dw, db, do_, 3, H, R, nullptr);
        float got = 0.0f;
        cudaMemcpy(&got, do_ + 3, sizeof(float), cudaMemcpyDeviceToHost);
        CHECK(std::fabs(got - ref) < 1e-5f, "hy4_dfly_confidence got=%g ref=%g", got, ref);

        std::vector<float> logits(1000, -3.0f);
        logits[57] = 1.5f;
        logits[10] = 9.0f; logits[20] = 9.0f;  // tie: lowest index must win
        float* dlog = nullptr; int32_t* dtok = nullptr;
        cudaMalloc(&dlog, logits.size() * sizeof(float)); cudaMalloc(&dtok, sizeof(int32_t));
        cudaMemcpy(dlog, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice);
        hy4_dfly_argmax_f32(dlog, (int) logits.size(), dtok, nullptr);
        int32_t tok = -1;
        cudaMemcpy(&tok, dtok, sizeof(int32_t), cudaMemcpyDeviceToHost);
        CHECK(tok == 10, "hy4_dfly_argmax_f32 tie got=%d", tok);
        logits[10] = 2.0f;
        cudaMemcpy(dlog, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice);
        hy4_dfly_argmax_f32(dlog, (int) logits.size(), dtok, nullptr);
        cudaMemcpy(&tok, dtok, sizeof(int32_t), cudaMemcpyDeviceToHost);
        CHECK(tok == 20, "hy4_dfly_argmax_f32 max got=%d", tok);
        cudaFree(dh); cudaFree(dl); cudaFree(dw); cudaFree(db); cudaFree(do_); cudaFree(dlog); cudaFree(dtok);
    }

    // 5. hy4_indexpool_restore_tail: pos0=5, keep=2 -> tail holds positions 4,5,6 (rows 0,1,2)
    {
        constexpr int D = 128;
        std::vector<uint16_t> pre(4 * D), win(8 * D);
        for (auto& h : pre) h = f32_to_bf16(dist(rng));
        for (auto& h : win) h = f32_to_bf16(dist(rng));
        std::vector<uint16_t> tail(4 * D, 0);
        std::vector<int32_t> prepos(12), tailpos(12, -1);
        for (int i = 0; i < 12; ++i) prepos[i] = 100 + i;
        uint16_t *dpre = nullptr, *dwin = nullptr, *dtail = nullptr;
        int32_t *dprepos = nullptr, *dtailpos = nullptr;
        cudaMalloc(&dpre, pre.size() * sizeof(uint16_t)); cudaMalloc(&dwin, win.size() * sizeof(uint16_t));
        cudaMalloc(&dtail, tail.size() * sizeof(uint16_t)); cudaMalloc(&dprepos, 12 * sizeof(int32_t));
        cudaMalloc(&dtailpos, 12 * sizeof(int32_t));
        cudaMemcpy(dpre, pre.data(), pre.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dwin, win.data(), win.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dtail, tail.data(), tail.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dprepos, prepos.data(), 12 * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dtailpos, tailpos.data(), 12 * sizeof(int32_t), cudaMemcpyHostToDevice);
        std::vector<int32_t> winpos(8 * 3);
        for (int i = 0; i < 8; ++i) winpos[(size_t) i * 3] = 300 + i;  // image/mrope triples of the window rows
        winpos[0] = 5; winpos[1] = 6; winpos[2] = 7;   // row 5 (p-pos0=0)
        winpos[3] = 8; winpos[4] = 9; winpos[5] = 10;  // row 6 (p-pos0=1)
        int32_t* dwinpos = nullptr;
        cudaMalloc(&dwinpos, winpos.size() * sizeof(int32_t));
        cudaMemcpy(dwinpos, winpos.data(), winpos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        hy4_indexpool_restore_tail(dpre, dprepos, dwin, dwinpos, dtail, dtailpos, 5, 2, nullptr);
        cudaFree(dwinpos);
        cudaMemcpy(tail.data(), dtail, tail.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(tailpos.data(), dtailpos, 12 * sizeof(int32_t), cudaMemcpyDeviceToHost);
        // p=4 (<pos0): row 0 from pre row 0; p=5: row 1 from win[0]; p=6: row 2 from win[1]; row 3 untouched (0)
        for (int d = 0; d < D; ++d) {
            CHECK(tail[0 * D + d] == pre[0 * D + d], "restore tail row0 d=%d", d);
            CHECK(tail[1 * D + d] == win[0 * D + d], "restore tail row1 d=%d", d);
            CHECK(tail[2 * D + d] == win[1 * D + d], "restore tail row2 d=%d", d);
            CHECK(tail[3 * D + d] == 0, "restore tail row3 untouched d=%d", d);
        }
        for (int k = 0; k < 3; ++k) {
            CHECK(tailpos[0 * 3 + k] == prepos[0 * 3 + k], "restore pos3 row0 k=%d", k);
            CHECK(tailpos[1 * 3 + k] == winpos[k], "restore pos3 row1 k=%d got %d", k, tailpos[1 * 3 + k]);
            CHECK(tailpos[2 * 3 + k] == winpos[3 + k], "restore pos3 row2 k=%d got %d", k, tailpos[2 * 3 + k]);
            CHECK(tailpos[3 * 3 + k] == -1, "restore pos3 row3 untouched k=%d", k);
        }
    }

    // 6. hy4_pad_f32_to_bf16 + hy4_unpad_gemm_rows + per-row-invariant split-K boundary in hy4_mla_attend.
    {
        constexpr int B = 2, T = 3, K = 8, NPAD = 16, MOUT = 5;
        std::vector<float> a(B * T * K), padref(B * NPAD * K, 0.0f), cpad(B * NPAD * MOUT);
        for (float& v : a) v = dist(rng);
        for (int b = 0; b < B; ++b)
            for (int t = 0; t < T; ++t)
                for (int k = 0; k < K; ++k)
                    padref[(b * NPAD + t) * K + k] = bf16_round(a[(b * T + t) * K + k]);
        for (float& v : cpad) v = dist(rng);
        float* da = nullptr; uint16_t* dpad = nullptr; float* dcpad = nullptr; float* dout = nullptr;
        cudaMalloc(&da, a.size() * sizeof(float));
        cudaMalloc(&dpad, padref.size() * sizeof(uint16_t));
        cudaMalloc(&dcpad, cpad.size() * sizeof(float));
        cudaMalloc(&dout, B * T * MOUT * sizeof(float));
        cudaMemcpy(da, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice);
        hy4_pad_f32_to_bf16(da, dpad, B, T, K, NPAD, nullptr);
        std::vector<uint16_t> hpad(B * NPAD * K);
        cudaMemcpy(hpad.data(), dpad, hpad.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        float pad_err = 0.0f;
        for (int i = 0; i < B * NPAD * K; ++i) pad_err = std::max(pad_err, std::fabs(bf16_to_f32(hpad[i]) - padref[i]));
        CHECK(pad_err == 0.0f, "hy4_pad_f32_to_bf16 err=%g", pad_err);
        cudaMemcpy(dcpad, cpad.data(), cpad.size() * sizeof(float), cudaMemcpyHostToDevice);
        hy4_unpad_gemm_rows(dcpad, dout, B, T, MOUT, NPAD, nullptr);
        std::vector<float> hout(B * T * MOUT);
        cudaMemcpy(hout.data(), dout, hout.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float unpad_err = 0.0f;
        for (int b = 0; b < B; ++b)
            for (int t = 0; t < T; ++t)
                for (int m = 0; m < MOUT; ++m)
                    unpad_err = std::max(unpad_err, std::fabs(hout[(b * T + t) * MOUT + m] - cpad[(b * NPAD + t) * MOUT + m]));
        CHECK(unpad_err == 0.0f, "hy4_unpad_gemm_rows err=%g", unpad_err);
        cudaFree(da); cudaFree(dpad); cudaFree(dcpad); cudaFree(dout);

        // Split-K boundary: a window straddling position 127 must equal per-row T=1 calls row by row.
        constexpr int NH = 2, KD = 512, RD = 64, TOT = KD + RD, TW = 8, POS0 = 121, MAXK = 140;
        const int kv_rows = POS0 + TW;
        std::vector<float> hq(TW * NH * TOT);
        std::vector<uint16_t> hkv(kv_rows * TOT);
        std::vector<float> hsink(NH);
        for (float& v : hq) v = dist(rng);
        for (uint16_t& h : hkv) h = f32_to_bf16(dist(rng));
        for (float& v : hsink) v = dist(rng) * 0.1f;
        std::vector<int32_t> topk(TW * MAXK, -1), cnt(TW);
        for (int t = 0; t < TW; ++t) {
            cnt[t] = POS0 + t + 1;
            for (int i = 0; i < cnt[t]; ++i) topk[t * MAXK + i] = i;
        }
        std::vector<float> sk(
            hy4_mla_splitk_workspace_floats(16, NH, KD), 0.0f);
        float *dq = nullptr, *dout8 = nullptr, *dout1 = nullptr, *dsk = nullptr, *dsink = nullptr;
        uint16_t* dkv = nullptr;
        int32_t *dtk = nullptr, *dcnt = nullptr;
        cudaMalloc(&dq, hq.size() * sizeof(float));
        cudaMalloc(&dkv, hkv.size() * sizeof(uint16_t));
        cudaMalloc(&dsink, NH * sizeof(float));
        cudaMalloc(&dtk, topk.size() * sizeof(int32_t));
        cudaMalloc(&dcnt, TW * sizeof(int32_t));
        cudaMalloc(&dsk, sk.size() * sizeof(float));
        cudaMalloc(&dout8, NH * TW * KD * sizeof(float));
        cudaMalloc(&dout1, NH * TW * KD * sizeof(float));
        cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dkv, hkv.data(), hkv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dsink, hsink.data(), NH * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dtk, topk.data(), topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dcnt, cnt.data(), TW * sizeof(int32_t), cudaMemcpyHostToDevice);
        const float scale = 1.0f / std::sqrt(256.0f);
        hy4_mla_attend(dq, dkv, dsink, dtk, dcnt, dout8, dsk, TW, POS0, 0, 0, NH, KD, RD, MAXK, scale, nullptr, TW, 0);
        for (int t = 0; t < TW; ++t)
            hy4_mla_attend(dq + t * NH * TOT, dkv, dsink, dtk + t * MAXK, dcnt + t, dout1, dsk, 1, POS0 + t, 0, 0,
                           NH, KD, RD, MAXK, scale, nullptr, TW, t);
        std::vector<float> o8(NH * TW * KD), o1(NH * TW * KD);
        cudaMemcpy(o8.data(), dout8, o8.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(o1.data(), dout1, o1.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float attn_err = 0.0f;
        for (size_t i = 0; i < o8.size(); ++i) attn_err = std::max(attn_err, std::fabs(o8[i] - o1[i]));
        CHECK(attn_err < 1e-4f, "hy4_mla_attend window vs T=1 rows across pos 127 err=%g", attn_err);
        cudaFree(dq); cudaFree(dkv); cudaFree(dsink); cudaFree(dtk); cudaFree(dcnt); cudaFree(dsk);
        cudaFree(dout8); cudaFree(dout1);
    }
}

void test_moe_scatter_rows() {
    // Packed CPU-expert output rows scatter into their original (token, top-k) pair slots; exact FP32 copy,
    // negative destination indices are skipped and untouched rows stay unchanged.
    constexpr int NROWS = 5, DIM = 300, DST_ROWS = 8;
    std::vector<float> src(NROWS * DIM);
    for (int r = 0; r < NROWS; ++r)
        for (int d = 0; d < DIM; ++d) src[r * DIM + d] = static_cast<float>(r * 1000 + d);
    const std::vector<int32_t> idx = {3, -1, 0, 7, 2};
    std::vector<float> out(DST_ROWS * DIM, -7.0f);

    float *dsrc = nullptr, *dout = nullptr;
    int32_t* didx = nullptr;
    cudaMalloc(&dsrc, src.size() * sizeof(float));
    cudaMalloc(&dout, out.size() * sizeof(float));
    cudaMalloc(&didx, idx.size() * sizeof(int32_t));
    cudaMemcpy(dsrc, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dout, out.data(), out.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(didx, idx.data(), idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    hy4_moe_scatter_rows_f32(dsrc, didx, dout, NROWS, DIM, nullptr);
    cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost);

    std::vector<int> touched(DST_ROWS, 0);
    float max_err = 0.0f;
    for (int r = 0; r < NROWS; ++r) {
        if (idx[r] < 0) continue;
        touched[idx[r]] = 1;
        for (int d = 0; d < DIM; ++d)
            max_err = std::max(max_err, std::fabs(out[idx[r] * DIM + d] - src[r * DIM + d]));
    }
    CHECK(max_err == 0.0f, "hy4_moe_scatter_rows_f32 max_err=%g", max_err);
    for (int rr = 0; rr < DST_ROWS; ++rr) {
        if (touched[rr]) continue;
        for (int d = 0; d < DIM; ++d)
            CHECK(out[rr * DIM + d] == -7.0f, "untouched row %d col %d mutated", rr, d);
    }
    cudaFree(dsrc);
    cudaFree(dout);
    cudaFree(didx);
}

void test_doorbell_and_dpos() {
    // 1. Captured CUDA Graph doorbell round-trip (mixed hit+miss, all-hit, all-miss) vs hy4_moe_combine_f32.
    {
        constexpr int T = 4, K = 16, DIM = 1536, NEXP = 64, MOE_IDX = 3;
        constexpr int PAIRS = T * K;
        std::mt19937 rng(707);
        std::normal_distribution<float> nd(0.0f, 0.5f);

        cudaStream_t cu = nullptr;
        cudaStreamCreate(&cu);

        Hy4Doorbell* h_db = nullptr;
        Hy4Doorbell* d_db = nullptr;
        CHECK(cudaHostAlloc(&h_db, sizeof(Hy4Doorbell), cudaHostAllocMapped) == cudaSuccess, "doorbell host alloc");
        std::memset(h_db, 0, sizeof(Hy4Doorbell));
        CHECK(cudaHostGetDevicePointer(&d_db, h_db, 0) == cudaSuccess, "doorbell dev ptr");

        int32_t *d_rids = nullptr, *d_hbounds = nullptr, *d_hids = nullptr, *d_hdst = nullptr;
        unsigned long long* d_hblobs = nullptr;
        uint32_t* d_wid = nullptr;
        float *d_lin = nullptr, *d_gpu_out = nullptr, *d_w = nullptr, *d_out_db = nullptr, *d_out_ref = nullptr;
        float* d_all_out = nullptr;
        const uint8_t** d_etbl = nullptr;

        cudaMalloc(&d_rids, PAIRS * sizeof(int32_t));
        cudaMalloc(&d_hbounds, (PAIRS + 1) * sizeof(int32_t));
        cudaMalloc(&d_hids, PAIRS * sizeof(int32_t));
        cudaMalloc(&d_hdst, PAIRS * sizeof(int32_t));
        cudaMalloc(&d_hblobs, PAIRS * sizeof(unsigned long long));
        cudaMalloc(&d_wid, sizeof(uint32_t));
        cudaMalloc(&d_lin, T * DIM * sizeof(float));
        cudaMalloc(&d_gpu_out, PAIRS * DIM * sizeof(float));
        cudaMalloc(&d_all_out, PAIRS * DIM * sizeof(float));
        cudaMalloc(&d_w, PAIRS * sizeof(float));
        cudaMalloc(&d_out_db, T * DIM * sizeof(float));
        cudaMalloc(&d_out_ref, T * DIM * sizeof(float));
        cudaMalloc(&d_etbl, (MOE_IDX + 1) * NEXP * sizeof(const uint8_t*));

        // Capture plan_and_ring + combine_hits + l2_readahead + wait_add into a single CUDA graph.
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK(cudaStreamBeginCapture(cu, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "begin capture");
        hy4_doorbell_plan_and_ring(d_rids, d_w, d_lin, d_etbl, MOE_IDX, NEXP, T, K, DIM, d_wid,
                                   d_hblobs, d_hbounds, d_hids, d_hdst, d_db, cu);
        hy4_doorbell_combine_hits_f32(d_db, MOE_IDX, d_gpu_out, d_w, d_out_db, T, K, DIM, cu);
        hy4_l2_readahead(d_gpu_out, PAIRS * DIM * sizeof(float), cu);
        hy4_doorbell_wait_add_f32(d_db, MOE_IDX, d_out_db, T, DIM, d_wid, cu);
        CHECK(cudaStreamEndCapture(cu, &graph) == cudaSuccess && graph != nullptr, "end capture");
        CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess, "graph instantiate");
        cudaGraphDestroy(graph);

        std::vector<float> h_lin(T * DIM), h_w(PAIRS), h_all(PAIRS * DIM), h_gpu(PAIRS * DIM);
        for (float& v : h_lin) v = nd(rng);
        for (float& v : h_w) v = 0.05f + 0.05f * std::fabs(nd(rng));
        for (float& v : h_all) v = nd(rng);
        cudaMemcpy(d_lin, h_lin.data(), h_lin.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_all_out, h_all.data(), h_all.size() * sizeof(float), cudaMemcpyHostToDevice);

        // Run 3 cases on the same captured graph: mode 0 = mixed, mode 1 = all-hit, mode 2 = all-miss.
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<const uint8_t*> h_etbl((MOE_IDX + 1) * NEXP, nullptr);
            for (int e = 0; e < NEXP; ++e) {
                const bool resident = (mode == 1) || (mode == 0 && (e % 2 == 0));
                if (resident) {
                    h_etbl[MOE_IDX * NEXP + e] = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(0x10000 + e * 64));
                }
            }
            std::vector<int32_t> h_rids(PAIRS);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    // Deliberately unsorted expert IDs with cross-token reuse.
                    h_rids[t * K + k] = (NEXP - 1 - ((k * 3 + t * 5 + mode * 7) % NEXP));
                }
            }
            // Populate GPU slot output with h_all for hits and sentinel NaN for misses (proves GPU never reads GPU slot for misses).
            for (int p = 0; p < PAIRS; ++p) {
                const bool is_hit = (h_etbl[MOE_IDX * NEXP + h_rids[p]] != nullptr);
                for (int d = 0; d < DIM; ++d) {
                    h_gpu[p * DIM + d] = is_hit ? h_all[p * DIM + d] : std::nanf("");
                }
            }
            const uint32_t win_id = static_cast<uint32_t>(mode + 1);
            cudaMemcpy(d_etbl, h_etbl.data(), h_etbl.size() * sizeof(const uint8_t*), cudaMemcpyHostToDevice);
            cudaMemcpy(d_rids, h_rids.data(), h_rids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_gpu_out, h_gpu.data(), h_gpu.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_wid, &win_id, sizeof(uint32_t), cudaMemcpyHostToDevice);

            CHECK(cudaGraphLaunch(exec, cu) == cudaSuccess, "graph launch mode=%d", mode);
            (void) cudaStreamQuery(cu);

            Hy4DoorbellLayer* lay = &h_db->layers[MOE_IDX];
            uint32_t seq_val = 0;
            for (;;) {
                seq_val = std::atomic_ref<uint32_t>(lay->seq).load(std::memory_order_acquire);
                if ((seq_val >> 8) == win_id) break;
            }
            const int miss_ng = static_cast<int>(seq_val & 0xffu);
            if (mode == 1) CHECK(miss_ng == 0, "all-hit mode had miss_ng=%d", miss_ng);
            if (mode == 2) CHECK(miss_ng > 0 && lay->hit_ng == 0, "all-miss mode bad counts hit=%u miss=%d", lay->hit_ng, miss_ng);

            // Verify ascending expert ID order for hits and misses.
            for (uint32_t g = 1; g < lay->hit_ng; ++g)
                CHECK(lay->hit_eids[g - 1] < lay->hit_eids[g], "hit_eids not strictly ascending");
            for (int g = 1; g < miss_ng; ++g)
                CHECK(lay->miss_eids[g - 1] < lay->miss_eids[g], "miss_eids not strictly ascending");

            if (miss_ng > 0) {
                // Verify latent_in arrived bit-exact.
                float max_in_err = 0.0f;
                for (int i = 0; i < T * DIM; ++i) max_in_err = std::max(max_in_err, std::fabs(lay->latent_in[i] - h_lin[i]));
                CHECK(max_in_err == 0.0f, "doorbell latent_in err=%g mode=%d", max_in_err, mode);

                // Accumulate CPU miss outputs per token in exact k order into lay->latent_cpu and release done.
                std::vector<int> slot_miss(PAIRS, 0);
                std::vector<float> slot_w(PAIRS, 0.0f);
                for (int g = 0; g < miss_ng; ++g) {
                    for (int r = lay->miss_offsets[g]; r < lay->miss_offsets[g + 1]; ++r) {
                        const int slot = lay->miss_slots[r];
                        slot_miss[slot] = 1;
                        slot_w[slot] = lay->miss_weights[r];
                    }
                }
                for (int t = 0; t < T; ++t) {
                    float* dst = lay->latent_cpu + static_cast<size_t>(t) * DIM;
                    bool first = true;
                    for (int k = 0; k < K; ++k) {
                        const int slot = t * K + k;
                        if (!slot_miss[slot]) continue;
                        const float w = slot_w[slot];
                        const float* src = h_all.data() + static_cast<size_t>(slot) * DIM;
                        if (first) {
                            for (int d = 0; d < DIM; ++d) dst[d] = w * src[d];
                            first = false;
                        } else {
                            for (int d = 0; d < DIM; ++d) dst[d] = std::fmaf(w, src[d], dst[d]);
                        }
                    }
                    if (first) std::memset(dst, 0, static_cast<size_t>(DIM) * sizeof(float));
                }
                std::atomic_ref<uint32_t>(lay->done).store(win_id, std::memory_order_release);
            }

            cudaStreamSynchronize(cu);

            // Compare against hy4_moe_combine_f32 reference (bit-exact for all-hit/all-miss, ~1e-6 associativity for mixed).
            hy4_moe_combine_f32(d_all_out, d_w, d_out_ref, T, K, DIM, cu);
            cudaStreamSynchronize(cu);

            std::vector<float> h_db_out(T * DIM), h_ref_out(T * DIM);
            std::vector<int32_t> h_bounds(PAIRS + 1);
            cudaMemcpy(h_db_out.data(), d_out_db, h_db_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_ref_out.data(), d_out_ref, h_ref_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_bounds.data(), d_hbounds, h_bounds.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);

            // Trailing empty segments in hit_bounds must all equal hit_bounds[hit_ng].
            const int hit_rows = h_bounds[lay->hit_ng];
            for (int g = static_cast<int>(lay->hit_ng); g <= PAIRS; ++g) {
                CHECK(h_bounds[g] == hit_rows, "trailing hit_bounds[%d]=%d != %d", g, h_bounds[g], hit_rows);
            }
            float max_err = 0.0f;
            for (int i = 0; i < T * DIM; ++i) max_err = std::max(max_err, std::fabs(h_db_out[i] - h_ref_out[i]));
            std::printf("hy4_doorbell graph mode=%d (hits=%u misses=%d) max_abs=%g\n", mode, lay->hit_ng, miss_ng, max_err);
            const float tol = (mode == 0) ? 1e-5f : 0.0f;
            CHECK(max_err <= tol, "hy4_doorbell mode=%d max_abs=%g > %g", mode, max_err, tol);
        }

        cudaGraphExecDestroy(exec);
        cudaFree(d_rids); cudaFree(d_hbounds); cudaFree(d_hids); cudaFree(d_hdst);
        cudaFree(d_hblobs); cudaFree(d_wid); cudaFree(d_lin); cudaFree(d_gpu_out);
        cudaFree(d_all_out); cudaFree(d_w); cudaFree(d_out_db); cudaFree(d_out_ref);
        cudaFree(d_etbl);
        cudaFreeHost(h_db);
        cudaStreamDestroy(cu);
    }

    // 2. Bit-exact parity of _dpos kernels vs scalar-pos kernels (including rope_pos != pos and both splitk modes).
    {
        constexpr int T = 4, H = 8, L = 512, NOPE = 192, ROPE = 64, KDIM = L + ROPE, RING = 64;
        constexpr int POS0 = 135, ROPE0 = 91;  // intentionally POS0 != ROPE0 (post-image M-RoPE lag)
        std::mt19937 rng(808);
        std::normal_distribution<float> nd(0.0f, 0.4f);

        std::vector<float> h_qb(T * H * (NOPE + ROPE)), h_kva(T * KDIM);
        std::vector<uint16_t> h_kv_norm(L);
        for (float& v : h_qb) v = nd(rng);
        for (float& v : h_kva) v = nd(rng);
        for (uint16_t& w : h_kv_norm) w = f32_to_bf16(0.8f + 0.1f * nd(rng));

        std::vector<int32_t> h_mrope3(T * 3);
        for (int t = 0; t < T; ++t) h_mrope3[t * 3 + 0] = h_mrope3[t * 3 + 1] = h_mrope3[t * 3 + 2] = ROPE0 + t;

        float *d_qb = nullptr, *d_kva = nullptr, *d_qn1 = nullptr, *d_qn2 = nullptr, *d_qr1 = nullptr, *d_qr2 = nullptr;
        uint16_t *d_kvn = nullptr, *d_kv1 = nullptr, *d_kv2 = nullptr;
        int32_t *d_mr = nullptr, *d_pos = nullptr, *d_rpos = nullptr;
        cudaMalloc(&d_qb, h_qb.size() * sizeof(float));
        cudaMalloc(&d_kva, h_kva.size() * sizeof(float));
        cudaMalloc(&d_kvn, h_kv_norm.size() * sizeof(uint16_t));
        cudaMalloc(&d_qn1, H * T * NOPE * sizeof(float));
        cudaMalloc(&d_qn2, H * T * NOPE * sizeof(float));
        cudaMalloc(&d_qr1, T * H * ROPE * sizeof(float));
        cudaMalloc(&d_qr2, T * H * ROPE * sizeof(float));
        cudaMalloc(&d_kv1, RING * KDIM * sizeof(uint16_t));
        cudaMalloc(&d_kv2, RING * KDIM * sizeof(uint16_t));
        cudaMalloc(&d_mr, h_mrope3.size() * sizeof(int32_t));
        cudaMalloc(&d_pos, sizeof(int32_t));
        cudaMalloc(&d_rpos, sizeof(int32_t));

        cudaMemset(d_kv1, 0, RING * KDIM * sizeof(uint16_t));
        cudaMemset(d_kv2, 0, RING * KDIM * sizeof(uint16_t));
        cudaMemcpy(d_qb, h_qb.data(), h_qb.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_kva, h_kva.data(), h_kva.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_kvn, h_kv_norm.data(), h_kv_norm.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_mr, h_mrope3.data(), h_mrope3.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        const int32_t p0 = POS0, rp0 = ROPE0;
        cudaMemcpy(d_pos, &p0, sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rpos, &rp0, sizeof(int32_t), cudaMemcpyHostToDevice);

        hy4_mla_prep_and_kv_write(d_qb, d_kva, d_kvn, d_qn1, d_qr1, d_kv1, d_mr, T, POS0, RING, H, L, NOPE, ROPE,
                                  1e-6f, 10000.0f, 11, 11, 10, nullptr);
        hy4_mla_prep_and_kv_write_dpos(d_qb, d_kva, d_kvn, d_qn2, d_qr2, d_kv2, T, d_pos, d_rpos, RING, H, L, NOPE, ROPE,
                                       1e-6f, 10000.0f, 11, 11, 10, nullptr);
        cudaDeviceSynchronize();

        std::vector<float> qn1(H * T * NOPE), qn2(H * T * NOPE), qr1(T * H * ROPE), qr2(T * H * ROPE);
        std::vector<uint16_t> kv1(RING * KDIM), kv2(RING * KDIM);
        cudaMemcpy(qn1.data(), d_qn1, qn1.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(qn2.data(), d_qn2, qn2.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(qr1.data(), d_qr1, qr1.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(qr2.data(), d_qr2, qr2.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(kv1.data(), d_kv1, kv1.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(kv2.data(), d_kv2, kv2.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);

        CHECK(qn1 == qn2, "hy4_mla_prep_and_kv_write_dpos q_nope mismatch");
        CHECK(qr1 == qr2, "hy4_mla_prep_and_kv_write_dpos q_rot mismatch");
        CHECK(kv1 == kv2, "hy4_mla_prep_and_kv_write_dpos kv_cache mismatch");

        // Also verify hy4_mla_attend_dpos vs hy4_mla_attend for splitk=true (POS0=135) and splitk=false (POS0=32).
        std::vector<float> hq(T * H * KDIM), hsinks(H);
        for (float& v : hq) v = nd(rng);
        for (float& v : hsinks) v = -0.3f + 0.2f * nd(rng);
        for (uint16_t& v : kv1) v = f32_to_bf16(nd(rng));
        cudaMemcpy(d_kv1, kv1.data(), kv1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

        float *dq = nullptr, *dsinks = nullptr, *dsk = nullptr, *do1 = nullptr, *do2 = nullptr;
        const size_t sk_n = hy4_mla_splitk_workspace_floats(T, H, L);
        cudaMalloc(&dq, hq.size() * sizeof(float));
        cudaMalloc(&dsinks, hsinks.size() * sizeof(float));
        cudaMalloc(&dsk, sk_n * sizeof(float));
        cudaMalloc(&do1, H * T * L * sizeof(float));
        cudaMalloc(&do2, H * T * L * sizeof(float));
        cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dsinks, hsinks.data(), hsinks.size() * sizeof(float), cudaMemcpyHostToDevice);

        for (int use_sk = 0; use_sk < 2; ++use_sk) {
            const int32_t ap = use_sk ? 135 : 24;
            cudaMemcpy(d_pos, &ap, sizeof(int32_t), cudaMemcpyHostToDevice);
            const float sc = 1.0f / std::sqrt(256.0f);
            hy4_mla_attend(dq, d_kv1, dsinks, nullptr, nullptr, do1, dsk, T, ap, 64, RING, H, L, ROPE, 0, sc, nullptr);
            hy4_mla_attend_dpos(dq, d_kv1, dsinks, nullptr, nullptr, do2, dsk, T, d_pos, use_sk != 0, 64, RING, H, L, ROPE, 0, sc, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> o1(H * T * L), o2(H * T * L);
            cudaMemcpy(o1.data(), do1, o1.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(o2.data(), do2, o2.size() * sizeof(float), cudaMemcpyDeviceToHost);
            CHECK(o1 == o2, "hy4_mla_attend_dpos splitk=%d mismatch", use_sk);
        }
        std::printf("hy4_mla_*_dpos bit-exact parity: PASS\n");

        cudaFree(dq); cudaFree(dsinks); cudaFree(dsk); cudaFree(do1); cudaFree(do2);
        cudaFree(d_qb); cudaFree(d_kva); cudaFree(d_kvn); cudaFree(d_qn1); cudaFree(d_qn2);
        cudaFree(d_qr1); cudaFree(d_qr2); cudaFree(d_kv1); cudaFree(d_kv2);
        cudaFree(d_mr); cudaFree(d_pos); cudaFree(d_rpos);
    }
}

void test_indexpool_row_tiled_parity() {
    constexpr int T = 200;
    constexpr int POS0 = 2200;
    constexpr int MAX_GROUPS = 1024;
    constexpr int N_HEADS = 16;
    constexpr int DIM = 128;
    constexpr int GROUP_TOPK = 256;
    constexpr int INDEX_TOPK = 2048;
    constexpr int kTile = 64;

    std::mt19937 rng(7777);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_q(T * N_HEADS * DIM), h_hw(T * N_HEADS);
    std::vector<uint16_t> h_pk(MAX_GROUPS * DIM);
    for (float& v : h_q) v = nd(rng);
    for (float& v : h_hw) v = std::fabs(nd(rng)) + 0.05f;
    for (uint16_t& v : h_pk) v = f32_to_bf16(nd(rng));

    float *d_q = nullptr, *d_hw = nullptr, *d_sc_full = nullptr, *d_sc_tile = nullptr;
    uint16_t* d_pk = nullptr;
    int32_t *d_idx_full = nullptr, *d_cnt_full = nullptr, *d_idx_tile = nullptr, *d_cnt_tile = nullptr;
    cudaMalloc(&d_q, h_q.size() * sizeof(float));
    cudaMalloc(&d_hw, h_hw.size() * sizeof(float));
    cudaMalloc(&d_pk, h_pk.size() * sizeof(uint16_t));
    cudaMalloc(&d_sc_full, static_cast<size_t>(T) * MAX_GROUPS * sizeof(float));
    cudaMalloc(&d_sc_tile, static_cast<size_t>(kTile) * MAX_GROUPS * sizeof(float));
    cudaMalloc(&d_idx_full, static_cast<size_t>(T) * INDEX_TOPK * sizeof(int32_t));
    cudaMalloc(&d_cnt_full, static_cast<size_t>(T) * sizeof(int32_t));
    cudaMalloc(&d_idx_tile, static_cast<size_t>(T) * INDEX_TOPK * sizeof(int32_t));
    cudaMalloc(&d_cnt_tile, static_cast<size_t>(T) * sizeof(int32_t));
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_hw, h_hw.data(), h_hw.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pk, h_pk.data(), h_pk.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    hy4_indexpool_select(d_q, d_hw, d_pk, d_sc_full, d_idx_full, d_cnt_full,
                         T, POS0, MAX_GROUPS, N_HEADS, DIM, GROUP_TOPK, INDEX_TOPK, nullptr);
    for (int off = 0; off < T; off += kTile) {
        const int it = std::min(kTile, T - off);
        hy4_indexpool_select(d_q + static_cast<size_t>(off) * N_HEADS * DIM,
                             d_hw + static_cast<size_t>(off) * N_HEADS,
                             d_pk, d_sc_tile,
                             d_idx_tile + static_cast<size_t>(off) * INDEX_TOPK,
                             d_cnt_tile + off,
                             it, POS0 + off, MAX_GROUPS, N_HEADS, DIM, GROUP_TOPK, INDEX_TOPK, nullptr);
    }
    cudaDeviceSynchronize();

    std::vector<int32_t> idx_full(static_cast<size_t>(T) * INDEX_TOPK), idx_tile(static_cast<size_t>(T) * INDEX_TOPK);
    std::vector<int32_t> cnt_full(T), cnt_tile(T);
    cudaMemcpy(idx_full.data(), d_idx_full, idx_full.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(cnt_full.data(), d_cnt_full, cnt_full.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(idx_tile.data(), d_idx_tile, idx_tile.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(cnt_tile.data(), d_cnt_tile, cnt_tile.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);

    CHECK(cnt_full == cnt_tile, "hy4_indexpool_select 64-row tiled counts mismatch");
    for (int t = 0; t < T; ++t) {
        const int c = cnt_full[t];
        CHECK(c > 0 && c <= INDEX_TOPK, "hy4_indexpool_select valid count at row %d", t);
        for (int k = 0; k < c; ++k) {
            const size_t pos = static_cast<size_t>(t) * INDEX_TOPK + static_cast<size_t>(k);
            if (idx_full[pos] != idx_tile[pos]) {
                CHECK(false, "hy4_indexpool_select 64-row tiled idx mismatch at row %d k=%d (%d vs %d)",
                      t, k, idx_full[pos], idx_tile[pos]);
                break;
            }
        }
    }
    std::printf("hy4_indexpool_select 64-row tiled parity: PASS\n");
    cudaFree(d_q); cudaFree(d_hw); cudaFree(d_pk); cudaFree(d_sc_full); cudaFree(d_sc_tile);
    cudaFree(d_idx_full); cudaFree(d_cnt_full); cudaFree(d_idx_tile); cudaFree(d_cnt_tile);
}

}  // namespace

int main() {
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        std::printf("hy4flash_kernels_parity: no CUDA device, skipping\n");
        return 77;
    }
    test_rms_norm();
    test_mla_attend_with_sinks();
    test_mla_attend_warp_prompt();
    test_mla_attend_tc_prompt();
    test_engram_combine();
    test_indexpool_long_ctx();
    test_indexpool_row_tiled_parity();
    test_dfly_kernels();
    test_moe_scatter_rows();
    test_doorbell_and_dpos();
    if (g_fail == 0) {
        std::printf("hy4flash_kernels_parity: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "hy4flash_kernels_parity: %d FAILURES\n", g_fail);
    return 1;
}
