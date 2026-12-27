// tests/models/nemochonk/nemochonk_expert_parity_test.cpp - CPU vs GPU NemoChonk MXFP4 routed-expert decode parity.
//
// The CPU pool and the GPU grouped kernels run the same math: q8_1 activation blocks, per-block MXFP4 integer dot,
// clamped ReLU^2 at the model's 16.0 cap, q8_1 of H, and the down projection.  This test checks every stage on random
// MXFP4 weights and activations at the model's 768 x 4096 expert geometry, then compares the full routed latent.
// Exits 77 when there is no CUDA device.
#include "moengine/kernels/cpu/expert_layout.hpp"
#include "moengine/kernels/cpu/mxfp4_avx2.hpp"
#include "moengine/kernels/cpu/mxfp4_mxfp8_avx2.hpp"
#include "moengine/kernels/cpu/q8_1_row.hpp"
#include "moengine/kernels/expert_plan.hpp"
#include "moengine/kernels/iq_kernels.hpp"
#include "moengine/kernels/native_mmvq.hpp"
#include "models/nemochonk/kernels/nemochonk_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = moengine::kernels::cpu;
namespace K = moengine::models::nemochonk::kernels;

namespace {

constexpr int kH = 768;
constexpr int kFF = 4096;
constexpr float kClamp = 16.0f;

int g_fail = 0;

void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(err));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)), "cudaMalloc");
    return p;
}

template <typename T>
void upload(T* d, const std::vector<T>& h) {
    if (h.empty()) return;
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

template <typename T>
std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n == 0) return h;
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

struct Diff {
    double max_abs = 0.0;
    double max_rel = 0.0;
    size_t nonfinite = 0;
    size_t bad = 0;
};

Diff compare(const std::vector<float>& got, const std::vector<float>& ref, double atol, double rtol) {
    Diff d;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        if (!std::isfinite(g)) {
            ++d.nonfinite;
            continue;
        }
        const double ad = std::fabs(g - r);
        const double denom = std::max(std::fabs(r), 1.0);
        d.max_abs = std::max(d.max_abs, ad);
        d.max_rel = std::max(d.max_rel, ad / denom);
        if (ad > atol + rtol * std::fabs(r)) ++d.bad;
    }
    return d;
}

void report(const char* name, const Diff& d, double atol, double rtol) {
    const bool ok = d.nonfinite == 0 && d.bad == 0;
    std::printf("  %-36s max_abs=%.3e max_rel=%.3e nonfinite=%zu %s\n", name, d.max_abs, d.max_rel, d.nonfinite,
                ok ? "ok" : "FAIL");
    if (!ok) {
        std::printf("    (atol=%.1e rtol=%.1e bad=%zu)\n", atol, rtol, d.bad);
        ++g_fail;
    }
}

void fill_mxfp4(uint8_t* dst, int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    const int nb = cols / 32;
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + static_cast<size_t>(r) * static_cast<size_t>(nb) * 17;
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = row + static_cast<size_t>(b) * 17;
            blk[0] = static_cast<uint8_t>(119 + rng() % 4);   // E8M0 exponents 119..122 (2^-9 .. 2^-6)
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = static_cast<uint8_t>(rng() & 0x0f);
                const uint8_t hi = static_cast<uint8_t>(rng() & 0x0f);
                blk[1 + j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
}

void run_case(const char* label, uint32_t seed, int T) {
    std::printf("%s (T=%d, H=%d, FF=%d):\n", label, T, kH, kFF);
    const int nbH = kH / 32, nbFF = kFF / 32;
    const size_t w1_row = static_cast<size_t>(nbH) * 17;
    const size_t w2_row = static_cast<size_t>(nbFF) * 17;
    const size_t w1_bytes = static_cast<size_t>(kFF) * w1_row;
    const size_t w2_bytes = static_cast<size_t>(kH) * w2_row;
    std::vector<uint8_t> blob(w1_bytes + w2_bytes);
    fill_mxfp4(blob.data(), kFF, kH, seed * 7u + 1u);
    fill_mxfp4(blob.data() + w1_bytes, kH, kFF, seed * 7u + 2u);

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 10.0f);
    std::vector<float> x(static_cast<size_t>(T) * kH);
    for (auto& v : x) v = nd(rng);
    std::vector<float> weights(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) weights[static_cast<size_t>(t)] = 0.4f + 0.3f * static_cast<float>(t);

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    uint8_t* d_blob = dalloc<uint8_t>(blob.size());
    upload(d_blob, blob);
    float* d_x = dalloc<float>(x.size());
    upload(d_x, x);
    const size_t xq_row = static_cast<size_t>(nbH) * 36;
    const size_t hq_row = static_cast<size_t>(nbFF) * 36;
    uint8_t* d_xq = dalloc<uint8_t>(static_cast<size_t>(T) * xq_row);
    uint8_t* d_hq = dalloc<uint8_t>(static_cast<size_t>(T) * hq_row);
    void** d_gblobs = dalloc<void*>(1);
    int32_t* d_goff = dalloc<int32_t>(2);
    int32_t* d_gtok = dalloc<int32_t>(static_cast<size_t>(T));
    float* d_gw = dalloc<float>(static_cast<size_t>(T));
    float* d_raw = dalloc<float>(static_cast<size_t>(T) * std::max(kH, kFF));
    float* d_lat = dalloc<float>(static_cast<size_t>(T) * kH);

    void* gh[1] = {d_blob};
    ck(cudaMemcpy(d_gblobs, gh, sizeof(gh), cudaMemcpyHostToDevice), "gb blob");
    const int32_t off[2] = {0, T};
    ck(cudaMemcpy(d_goff, off, sizeof(off), cudaMemcpyHostToDevice), "gb off");
    std::vector<int32_t> tok(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) tok[static_cast<size_t>(t)] = t;
    upload(d_gtok, tok);

    // 1. Activation quantization: CPU q8_1 row bytes vs GPU quantize_f32_to_q8_1.
    std::vector<uint8_t> xq_cpu(static_cast<size_t>(T) * xq_row);
    for (int t = 0; t < T; ++t)
        cpu::quantize_f32_q8_1_row(x.data() + static_cast<size_t>(t) * kH, kH,
                                   xq_cpu.data() + static_cast<size_t>(t) * xq_row);
    K::quantize_f32_to_q8_1(d_x, d_xq, T, kH, stream);
    ck(cudaStreamSynchronize(stream), "quant x");
    const std::vector<uint8_t> xq_gpu = download(d_xq, static_cast<size_t>(T) * xq_row);
    const bool xq_same = xq_cpu == xq_gpu;
    std::printf("  %-36s %s\n", "activation q8_1 bytes (CPU vs GPU)", xq_same ? "exact" : "DIFFER");
    if (!xq_same) ++g_fail;

    {   // finite-scale guard on a huge activation, the q8_1_finite rule on both sides
        std::vector<float> ext(32, 0.0f);
        ext[0] = 1.0e8f;
        ext[1] = -1.0e8f;
        for (int i = 2; i < 32; ++i) ext[static_cast<size_t>(i)] = std::sin(static_cast<float>(i));
        std::vector<uint8_t> qc(36), qg(36);
        cpu::quantize_f32_q8_1_row(ext.data(), 32, qc.data());
        float* d_e = dalloc<float>(32);
        uint8_t* d_q = dalloc<uint8_t>(36);
        upload(d_e, ext);
        K::quantize_f32_to_q8_1(d_e, d_q, 1, 32, stream);
        ck(cudaStreamSynchronize(stream), "quant extreme");
        const std::vector<uint8_t> qgg = download(d_q, 36);
        qg = qgg;
        std::printf("  %-36s %s\n", "extreme activation q8_1 finite bytes", qc == qg ? "exact" : "DIFFER");
        if (qc != qg) ++g_fail;
        cudaFree(d_e);
        cudaFree(d_q);
    }

    // 2. W1 raw dot: CPU matched kernel vs GPU mxfp4 dot (the grouped W2 kernel with w1_bytes=0 is the raw row dot).
    std::vector<const void*> act_ptrs(static_cast<size_t>(T));
    std::vector<float*> h_ptrs(static_cast<size_t>(T));
    std::vector<float> h_cpu(static_cast<size_t>(T) * kFF), h_gpu;
    for (int t = 0; t < T; ++t) {
        act_ptrs[static_cast<size_t>(t)] = xq_cpu.data() + static_cast<size_t>(t) * xq_row;
        h_ptrs[static_cast<size_t>(t)] = h_cpu.data() + static_cast<size_t>(t) * kFF;
    }
    cpu::mxfp4_256_q8_1_down_rows(blob.data(), w1_row, kH, act_ptrs.data(), T, h_ptrs.data(), 0, kFF);

    std::vector<float> ones(static_cast<size_t>(T), 1.0f);
    upload(d_gw, ones);
    ck(cudaMemset(d_raw, 0, static_cast<size_t>(T) * kFF * sizeof(float)), "zero raw");
    K::mxfp4_expert_w2_grouped_dp4a(d_xq, reinterpret_cast<const void* const*>(d_gblobs), d_goff, d_gtok, d_gw, d_raw, 1,
                                    kFF, kH, 0, stream);
    ck(cudaStreamSynchronize(stream), "gpu w1 raw");
    h_gpu = download(d_raw, static_cast<size_t>(T) * kFF);
    report("W1 raw dot (CPU vs GPU)", compare(h_cpu, h_gpu, 1e-4, 1e-6), 1e-4, 1e-6);

    // 3. Clamped ReLU^2 at 16.0: CPU host formula vs GPU clamped_relu2_inplace.
    std::vector<float> hr_cpu = h_cpu;
    const float inv_clamp = 1.0f / kClamp;
    for (float& v : hr_cpu) {
        if (v > 0.0f) {
            const float c = kClamp * std::tanh(v * inv_clamp);
            v = c * c;
        } else {
            v = 0.0f;
        }
    }
    float* d_hr = dalloc<float>(h_gpu.size());
    upload(d_hr, h_gpu);
    K::clamped_relu2_inplace(d_hr, static_cast<int64_t>(h_gpu.size()), kClamp, stream);
    ck(cudaStreamSynchronize(stream), "gpu relu2");
    const std::vector<float> hr_gpu = download(d_hr, h_gpu.size());
    report("clamped relu2 (CPU vs GPU)", compare(hr_cpu, hr_gpu, 2e-4, 2e-6), 2e-4, 2e-6);

    // 4. H q8_1 quantization from the same relu2 values: CPU vs GPU bytes.
    std::vector<uint8_t> hq_cpu(static_cast<size_t>(T) * hq_row);
    for (int t = 0; t < T; ++t)
        cpu::quantize_f32_q8_1_row(hr_cpu.data() + static_cast<size_t>(t) * kFF, kFF,
                                   hq_cpu.data() + static_cast<size_t>(t) * hq_row);
    float* d_hrelu = dalloc<float>(hr_cpu.size());
    upload(d_hrelu, hr_cpu);
    uint8_t* d_hq_check = dalloc<uint8_t>(hq_cpu.size());
    K::quantize_f32_to_q8_1(d_hrelu, d_hq_check, T, kFF, stream);
    ck(cudaStreamSynchronize(stream), "gpu quant h");
    const std::vector<uint8_t> hq_gpu_check = download(d_hq_check, hq_cpu.size());
    std::printf("  %-36s %s\n", "H q8_1 bytes CPU vs GPU (same values)", hq_cpu == hq_gpu_check ? "exact" : "DIFFER");
    if (hq_cpu != hq_gpu_check) ++g_fail;

    // 5. W2 raw dot on the same CPU-quantized H: CPU kernel vs GPU grouped W2 (weights 1).
    std::vector<float> o_cpu(static_cast<size_t>(T) * kH), o_gpu;
    for (int t = 0; t < T; ++t) act_ptrs[static_cast<size_t>(t)] = hq_cpu.data() + static_cast<size_t>(t) * hq_row;
    std::vector<float*> o_ptrs(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) o_ptrs[static_cast<size_t>(t)] = o_cpu.data() + static_cast<size_t>(t) * kH;
    cpu::mxfp4_256_q8_1_down_rows(blob.data() + w1_bytes, w2_row, kFF, act_ptrs.data(), T, o_ptrs.data(), 0, kH);
    uint8_t* d_hq_same = dalloc<uint8_t>(hq_cpu.size());
    upload(d_hq_same, hq_cpu);
    upload(d_gw, ones);
    ck(cudaMemset(d_raw, 0, static_cast<size_t>(T) * kH * sizeof(float)), "zero w2");
    K::mxfp4_expert_w2_grouped_dp4a(d_hq_same, reinterpret_cast<const void* const*>(d_gblobs), d_goff, d_gtok, d_gw,
                                    d_raw, 1, kH, kFF, w1_bytes, stream);
    ck(cudaStreamSynchronize(stream), "gpu w2 raw");
    o_gpu = download(d_raw, static_cast<size_t>(T) * kH);
    report("W2 raw dot (CPU vs GPU)", compare(o_cpu, o_gpu, 1e-4, 1e-6), 1e-4, 1e-6);

    // 6. Full routed-expert decode: CPU pipeline vs GPU grouped W1+relu2+q8_1 then W2+weighted sum.
    std::vector<float> latent_cpu(static_cast<size_t>(T) * kH);
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < kH; ++r)
            latent_cpu[static_cast<size_t>(t) * kH + r] = weights[static_cast<size_t>(t)] * o_cpu[static_cast<size_t>(t) * kH + r];

    ck(cudaMemset(d_hq, 0, static_cast<size_t>(T) * hq_row), "zero hq");
    K::mxfp4_expert_w1_grouped_dp4a(d_xq, reinterpret_cast<const void* const*>(d_gblobs), d_goff, d_gtok, d_hq, 1, kH,
                                    kFF, kClamp, stream);
    ck(cudaStreamSynchronize(stream), "gpu fused w1");
    const std::vector<uint8_t> hq_gpu_full = download(d_hq, static_cast<size_t>(T) * hq_row);
    size_t hq_diff = 0;
    for (size_t i = 0; i < hq_gpu_full.size(); ++i) hq_diff += hq_gpu_full[i] != hq_cpu[i];

    upload(d_gw, weights);
    ck(cudaMemset(d_lat, 0, static_cast<size_t>(T) * kH * sizeof(float)), "zero lat");
    K::mxfp4_expert_w2_grouped_dp4a(d_hq, reinterpret_cast<const void* const*>(d_gblobs), d_goff, d_gtok, d_gw, d_lat,
                                    1, kH, kFF, w1_bytes, stream);
    ck(cudaStreamSynchronize(stream), "gpu full w2");
    const std::vector<float> latent_gpu = download(d_lat, static_cast<size_t>(T) * kH);

    const double f_atol = hq_diff == 0 ? 1e-4 : 5e-2;
    const double f_rtol = hq_diff == 0 ? 1e-5 : 2e-3;
    std::printf("  %-36s %zu of %zu bytes differ\n", "full H q8_1 CPU vs GPU fused", hq_diff, hq_cpu.size());
    report("combined latent (CPU vs GPU)", compare(latent_cpu, latent_gpu, f_atol, f_rtol), f_atol, f_rtol);

    cudaFree(d_blob);
    cudaFree(d_x);
    cudaFree(d_xq);
    cudaFree(d_hq);
    cudaFree(d_gblobs);
    cudaFree(d_goff);
    cudaFree(d_gtok);
    cudaFree(d_gw);
    cudaFree(d_raw);
    cudaFree(d_lat);
    cudaFree(d_hr);
    cudaFree(d_hrelu);
    cudaFree(d_hq_check);
    cudaFree(d_hq_same);
}


// One CPU pipeline (the reference arithmetic of the older grouped dp4a decode path) for one expert blob's token row.
void cpu_expert_out(const uint8_t* blob, size_t w1_bytes, const float* x_row, std::vector<float>& out) {
    const int nbH = kH / 32, nbFF = kFF / 32;
    const size_t xq_row = static_cast<size_t>(nbH) * 36;
    const size_t hq_row = static_cast<size_t>(nbFF) * 36;
    std::vector<uint8_t> xq(xq_row), hq(hq_row);
    cpu::quantize_f32_q8_1_row(x_row, kH, xq.data());
    std::vector<float> h(static_cast<size_t>(kFF));
    const void* act_ptrs[1] = {xq.data()};
    float* h_ptrs[1] = {h.data()};
    cpu::mxfp4_256_q8_1_down_rows(blob, static_cast<size_t>(nbH) * 17, kH, act_ptrs, 1, h_ptrs, 0, kFF);
    const float inv_clamp = 1.0f / kClamp;
    for (float& v : h) {
        if (v > 0.0f) {
            const float c = kClamp * std::tanh(v * inv_clamp);
            v = c * c;
        } else {
            v = 0.0f;
        }
    }
    cpu::quantize_f32_q8_1_row(h.data(), kFF, hq.data());
    out.assign(static_cast<size_t>(kH), 0.0f);
    const void* hq_ptrs[1] = {hq.data()};
    float* o_ptrs[1] = {out.data()};
    cpu::mxfp4_256_q8_1_down_rows(blob + w1_bytes, static_cast<size_t>(nbFF) * 17, kFF, hq_ptrs, 1, o_ptrs, 0, kH);
}

void run_staged_case(const char* label, uint32_t seed, int T, int k, bool all_miss) {
    std::printf("%s (T=%d, k=%d, H=%d, FF=%d):\n", label, T, k, kH, kFF);
    const int nbH = kH / 32, nbFF = kFF / 32;
    const size_t w1_row = static_cast<size_t>(nbH) * 17;
    const size_t w2_row = static_cast<size_t>(nbFF) * 17;
    const size_t w1_bytes = static_cast<size_t>(kFF) * w1_row;
    const size_t w2_bytes = static_cast<size_t>(kH) * w2_row;
    const size_t blob_bytes = w1_bytes + w2_bytes;
    std::vector<uint8_t> blob_h[2];
    for (int e = 0; e < 2; ++e) {
        blob_h[e].resize(blob_bytes);
        fill_mxfp4(blob_h[e].data(), kFF, kH, seed * 11u + static_cast<uint32_t>(e) * 3u + 1u);
        fill_mxfp4(blob_h[e].data() + w1_bytes, kH, kFF, seed * 11u + static_cast<uint32_t>(e) * 3u + 2u);
    }

    const int pairs = T * k;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 10.0f);
    std::vector<float> x(static_cast<size_t>(T) * kH);
    for (auto& v : x) v = nd(rng);
    std::vector<int32_t> ids(static_cast<size_t>(pairs));
    std::vector<float> weights(static_cast<size_t>(pairs));
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < k; ++j) {
            ids[static_cast<size_t>(t) * k + j] = all_miss ? 2 : (t * 7 + j * 3) % 3;
            weights[static_cast<size_t>(t) * k + j] = 0.05f + 0.2f * static_cast<float>((t * k + j) % 5);
        }
    }
    std::vector<float> norm(static_cast<size_t>(kH));
    for (int i = 0; i < kH; ++i) norm[static_cast<size_t>(i)] = 0.5f + 0.5f * std::sin(static_cast<float>(i) * 0.013f);
    const float eps = 1e-5f;

    // CPU reference outputs per (token, expert) and the extra partial for the off-card expert (id 2).
    std::vector<std::vector<float>> cpu_out(static_cast<size_t>(T) * 3);
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e < 3; ++e) {
            if (e == 2)
                cpu_expert_out(blob_h[1].data(), w1_bytes, x.data() + static_cast<size_t>(t) * kH,
                               cpu_out[static_cast<size_t>(t) * 3 + e]);
            else
                cpu_expert_out(blob_h[e].data(), w1_bytes, x.data() + static_cast<size_t>(t) * kH,
                               cpu_out[static_cast<size_t>(t) * 3 + e]);
        }
    }
    std::vector<float> extra_h(static_cast<size_t>(T) * kH, 0.0f);
    std::vector<float> expected(static_cast<size_t>(T) * kH, 0.0f);
    for (int t = 0; t < T; ++t) {
        std::vector<double> v(static_cast<size_t>(kH), 0.0);
        for (int j = 0; j < k; ++j) {
            const int id = ids[static_cast<size_t>(t) * k + j];
            const float w = weights[static_cast<size_t>(t) * k + j];
            const std::vector<float>& o = cpu_out[static_cast<size_t>(t) * 3 + static_cast<size_t>(id)];
            for (int c = 0; c < kH; ++c) {
                v[static_cast<size_t>(c)] += static_cast<double>(w) * static_cast<double>(o[static_cast<size_t>(c)]);
                if (id == 2)
                    extra_h[static_cast<size_t>(t) * kH + c] += w * o[static_cast<size_t>(c)];
            }
        }
        double ss = 0.0;
        for (int c = 0; c < kH; ++c) ss += v[static_cast<size_t>(c)] * v[static_cast<size_t>(c)];
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(kH) + static_cast<double>(eps));
        for (int c = 0; c < kH; ++c)
            expected[static_cast<size_t>(t) * kH + c] = static_cast<float>(
                v[static_cast<size_t>(c)] * inv * static_cast<double>(norm[static_cast<size_t>(c)]));
    }

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    uint8_t* d_blob[2] = {dalloc<uint8_t>(blob_bytes), dalloc<uint8_t>(blob_bytes)};
    for (int e = 0; e < 2; ++e) upload(d_blob[e], blob_h[e]);
    unsigned long long tab[3] = {reinterpret_cast<unsigned long long>(d_blob[0]),
                                 reinterpret_cast<unsigned long long>(d_blob[1]), 0ull};
    unsigned long long* d_blobs = dalloc<unsigned long long>(3);
    ck(cudaMemcpy(d_blobs, tab, sizeof(tab), cudaMemcpyHostToDevice), "upload staged blobs");

    float* d_x = dalloc<float>(x.size());
    upload(d_x, x);
    int32_t* d_ids = dalloc<int32_t>(static_cast<size_t>(pairs));
    upload(d_ids, ids);
    float* d_w = dalloc<float>(static_cast<size_t>(pairs));
    upload(d_w, weights);
    float* d_norm = dalloc<float>(norm.size());
    upload(d_norm, norm);
    float* d_extra = dalloc<float>(extra_h.size());
    upload(d_extra, extra_h);
    const size_t xq_row = static_cast<size_t>(nbH) * 36;
    uint8_t* d_xq = dalloc<uint8_t>(static_cast<size_t>(T) * xq_row);
    unsigned long long* d_ptr = dalloc<unsigned long long>(static_cast<size_t>(pairs));
    int32_t* d_start = dalloc<int32_t>(static_cast<size_t>(pairs) + 2);
    int32_t* d_ng = dalloc<int32_t>(1);
    int32_t* d_dst = dalloc<int32_t>(static_cast<size_t>(pairs));
    int32_t* d_tok = dalloc<int32_t>(static_cast<size_t>(pairs));

    moengine::kernels::NativeExpertLayout L = moengine::kernels::native_expert_layout(39, 39, kH, kFF);
    moengine::kernels::native_expert_gateless(L, kClamp);
    const size_t scratch_b = moengine::kernels::native_expert_scratch_bytes(L, pairs);
    uint8_t* d_scratch = dalloc<uint8_t>(scratch_b);
    float* d_rows = dalloc<float>(static_cast<size_t>(pairs) * kH);
    float* d_out = dalloc<float>(static_cast<size_t>(T) * kH);

    const auto run_once = [&]() {
        ck(cudaMemsetAsync(d_rows, 0, static_cast<size_t>(pairs) * kH * sizeof(float), stream), "zero staged rows");
        moengine::kernels::native_quantize_q8_1(d_x, d_xq, kH, T, stream);
        moengine::kernels::moe_plan(d_ids, T, k, 3, d_blobs, d_ptr, d_start, d_ng, d_dst, d_tok, stream);
        moengine::kernels::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, std::min(pairs, 3), pairs,
                                               d_xq, d_scratch, d_rows, stream);
        K::latent_combine_slots_norm(d_rows, d_w, d_extra, d_norm, T, kH, k, eps, d_out, stream);
        ck(cudaStreamSynchronize(stream), "staged run");
    };
    run_once();
    const std::vector<float> got = download(d_out, static_cast<size_t>(T) * kH);
    report("staged native_expert_grouped + slots combine", compare(got, expected, 5e-2, 2e-3), 5e-2, 2e-3);
    if (all_miss) {
        const std::vector<float> rows = download(d_rows, static_cast<size_t>(pairs) * kH);
        size_t nz = 0;
        for (float v : rows) nz += v != 0.0f;
        std::printf("  %-36s %zu nonzero of %zu\n", "all-miss staged rows are zero", nz, rows.size());
        if (nz != 0) ++g_fail;
    }
    // Deterministic replay of the fixed-order combine and staged kernels must be bit-exact.
    run_once();
    const std::vector<float> got2 = download(d_out, static_cast<size_t>(T) * kH);
    const bool same = std::memcmp(got.data(), got2.data(), got.size() * sizeof(float)) == 0;
    std::printf("  %-36s %s\n", "staged decode replay bit-exact", same ? "exact" : "DIFFER");
    if (!same) ++g_fail;

    for (int e = 0; e < 2; ++e) cudaFree(d_blob[e]);
    cudaFree(d_blobs);
    cudaFree(d_x);
    cudaFree(d_ids);
    cudaFree(d_w);
    cudaFree(d_norm);
    cudaFree(d_extra);
    cudaFree(d_xq);
    cudaFree(d_ptr);
    cudaFree(d_start);
    cudaFree(d_ng);
    cudaFree(d_dst);
    cudaFree(d_tok);
    cudaFree(d_scratch);
    cudaFree(d_rows);
    cudaFree(d_out);
    cudaStreamDestroy(stream);
}

// ---- MXFP8 dynamic activation decode & wide-residual rounding parity (#87) ----
uint8_t f32_to_e4m3_ref(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u == 0u) return sign;
    if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    const int exp_f32 = static_cast<int>((abs_u >> 23) & 0xFFu) - 127;
    const uint32_t mant_f32 = abs_u & 0x7FFFFFu;
    int e4 = exp_f32 + 7;
    if (e4 > 0) {
        const uint32_t rem = mant_f32 & 0xFFFFFu;
        uint32_t m3 = mant_f32 >> 20;
        if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
            ++m3;
            if (m3 == 8u) { m3 = 0u; ++e4; }
        }
        if (e4 > 15 || (e4 == 15 && m3 > 6u)) return static_cast<uint8_t>(sign | 0x7Eu);
        return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | m3);
    }
    const int shift = 21 - e4;
    if (shift >= 25) return sign;
    const uint32_t full = 0x800000u | mant_f32;
    const uint32_t half = 1u << (shift - 1);
    const uint32_t mask = (1u << shift) - 1u;
    uint32_t m3 = full >> shift;
    const uint32_t rem = full & mask;
    if (rem > half || (rem == half && (m3 & 1u))) ++m3;
    if (m3 >= 8u) return static_cast<uint8_t>(sign | (1u << 3));
    return static_cast<uint8_t>(sign | m3);
}

float e4m3_to_f32_ref(uint8_t i) {
    const float s = (i & 0x80) ? -1.0f : 1.0f;
    const int e = (i >> 3) & 0xF;
    const int m = i & 0x7;
    if (e == 0) return s * std::ldexp(static_cast<float>(m), -9);
    if (e == 15 && m == 7) return 0.0f;
    return s * std::ldexp(static_cast<float>(8 + m), e - 10);
}

float ue8m0_to_f32_ref(uint8_t sb) {
    uint32_t bits = (sb == 0u) ? 0x00400000u : (static_cast<uint32_t>(sb) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void quantize_mxfp8_cpu_ref(const float* src, int cols, uint8_t* dst) {
    const int n_sb = cols / 128;
    for (int g = 0; g < n_sb; ++g) {
        uint8_t* sb_dst = dst + static_cast<size_t>(g) * 132;
        uint8_t* codes = sb_dst + 4;
        for (int sub = 0; sub < 4; ++sub) {
            const float* p = src + static_cast<size_t>(g) * 128 + static_cast<size_t>(sub) * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            uint8_t sb = 0u;
            float inv = 0.0f;
            if (amax > 0.0f) {
                const float ratio = amax * (1.0f / 448.0f);
                uint32_t bits = 0;
                std::memcpy(&bits, &ratio, sizeof(bits));
                int e = static_cast<int>((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                e = std::clamp(e, -127, 127);
                sb = static_cast<uint8_t>(e + 127);
                uint32_t inv_bits = (sb == 0u) ? 0x7F000000u : (static_cast<uint32_t>(254 - sb) << 23);
                std::memcpy(&inv, &inv_bits, sizeof(inv));
            }
            sb_dst[sub] = sb;
            for (int i = 0; i < 32; ++i) codes[sub * 32 + i] = f32_to_e4m3_ref(p[i] * inv);
        }
    }
}

void run_mxfp8_dense_parity(uint32_t seed, int T, int kNIn, int kNOut) {
    std::printf("=== mxfp8 dense parity (seed=0x%x, T=%d, n_in=%d, n_out=%d) ===\n", seed, T, kNIn, kNOut);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "stream");

    std::vector<float> h_w_f32(static_cast<size_t>(kNOut) * kNIn);
    std::vector<float> h_x_f32(static_cast<size_t>(T) * kNIn);
    for (float& v : h_w_f32) v = dist(rng);
    for (float& v : h_x_f32) v = dist(rng);

    const size_t row_mx8_b = static_cast<size_t>(kNIn / 128) * 132;
    std::vector<uint8_t> h_w_mx8(static_cast<size_t>(kNOut) * row_mx8_b);
    std::vector<uint8_t> h_x_mx8_cpu(static_cast<size_t>(T) * row_mx8_b);
    for (int r = 0; r < kNOut; ++r)
        quantize_mxfp8_cpu_ref(h_w_f32.data() + static_cast<size_t>(r) * kNIn, kNIn,
                               h_w_mx8.data() + static_cast<size_t>(r) * row_mx8_b);
    for (int t = 0; t < T; ++t)
        quantize_mxfp8_cpu_ref(h_x_f32.data() + static_cast<size_t>(t) * kNIn, kNIn,
                               h_x_mx8_cpu.data() + static_cast<size_t>(t) * row_mx8_b);

    float* d_x = dalloc<float>(h_x_f32.size());
    uint8_t* d_x_mx8 = dalloc<uint8_t>(h_x_mx8_cpu.size());
    uint8_t* d_w_mx8 = dalloc<uint8_t>(h_w_mx8.size());
    float* d_y = dalloc<float>(static_cast<size_t>(T) * kNOut);
    upload(d_x, h_x_f32);
    upload(d_w_mx8, h_w_mx8);
    moengine::kernels::native_quantize_mxfp8(d_x, d_x_mx8, kNIn, T, stream);
    moengine::kernels::native_mxfp8_a8_mmvq(d_w_mx8, d_x_mx8, d_y, kNIn, kNOut, T, stream);
    ck(cudaStreamSynchronize(stream), "mxfp8 mmvq");

    // double reference: the E4M3 operands are exact floats, so only the summation order can differ from the GPU.
    std::vector<float> y_ref(static_cast<size_t>(T) * kNOut, 0.0f);
    for (int t = 0; t < T; ++t) {
        const uint8_t* xr = h_x_mx8_cpu.data() + static_cast<size_t>(t) * row_mx8_b;
        for (int r = 0; r < kNOut; ++r) {
            const uint8_t* wr = h_w_mx8.data() + static_cast<size_t>(r) * row_mx8_b;
            double acc = 0.0;
            for (int g = 0; g < kNIn / 128; ++g) {
                const uint8_t* ws = wr + g * 132;
                const uint8_t* xs = xr + g * 132;
                for (int sub = 0; sub < 4; ++sub) {
                    const double sc = static_cast<double>(ue8m0_to_f32_ref(ws[sub])) * ue8m0_to_f32_ref(xs[sub]);
                    double s = 0.0;
                    for (int i = 0; i < 32; ++i)
                        s += static_cast<double>(e4m3_to_f32_ref(ws[4 + sub * 32 + i])) *
                             static_cast<double>(e4m3_to_f32_ref(xs[4 + sub * 32 + i]));
                    acc += sc * s;
                }
            }
            y_ref[static_cast<size_t>(t) * kNOut + r] = static_cast<float>(acc);
        }
    }
    const std::vector<float> y_gpu = download(d_y, y_ref.size());
    report("native_mxfp8_a8_mmvq (double vs GPU)", compare(y_gpu, y_ref, 5e-4, 5e-5), 5e-4, 5e-5);
    cudaFree(d_x);
    cudaFree(d_x_mx8);
    cudaFree(d_w_mx8);
    cudaFree(d_y);
    cudaStreamDestroy(stream);
}

void run_mxfp8_decode_parity(uint32_t seed, int T) {
    std::printf("=== mxfp8 decode parity (seed=0x%x, T=%d) ===\n", seed, T);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "stream");

    // 1. Dense MXFP8 x MXFP8: native_quantize_mxfp8 + native_mxfp8_a8_mmvq vs CPU reference.
    constexpr int kNIn = 512;
    constexpr int kNOut = 256;
    std::vector<float> h_w_f32(static_cast<size_t>(kNOut) * kNIn);
    std::vector<float> h_x_f32(static_cast<size_t>(T) * kNIn);
    for (float& v : h_w_f32) v = dist(rng);
    for (float& v : h_x_f32) v = dist(rng);

    const size_t row_mx8_b = static_cast<size_t>(kNIn / 128) * 132;
    std::vector<uint8_t> h_w_mx8(static_cast<size_t>(kNOut) * row_mx8_b);
    std::vector<uint8_t> h_x_mx8_cpu(static_cast<size_t>(T) * row_mx8_b);
    for (int r = 0; r < kNOut; ++r) quantize_mxfp8_cpu_ref(h_w_f32.data() + static_cast<size_t>(r) * kNIn, kNIn, h_w_mx8.data() + static_cast<size_t>(r) * row_mx8_b);
    for (int t = 0; t < T; ++t) quantize_mxfp8_cpu_ref(h_x_f32.data() + static_cast<size_t>(t) * kNIn, kNIn, h_x_mx8_cpu.data() + static_cast<size_t>(t) * row_mx8_b);

    float* d_x = dalloc<float>(h_x_f32.size());
    uint8_t* d_x_mx8 = dalloc<uint8_t>(h_x_mx8_cpu.size());
    uint8_t* d_w_mx8 = dalloc<uint8_t>(h_w_mx8.size());
    float* d_y = dalloc<float>(static_cast<size_t>(T) * kNOut);
    upload(d_x, h_x_f32);
    upload(d_w_mx8, h_w_mx8);
    moengine::kernels::native_quantize_mxfp8(d_x, d_x_mx8, kNIn, T, stream);
    moengine::kernels::native_mxfp8_a8_mmvq(d_w_mx8, d_x_mx8, d_y, kNIn, kNOut, T, stream);
    ck(cudaStreamSynchronize(stream), "mxfp8 mmvq");

    const std::vector<uint8_t> h_x_mx8_gpu = download(d_x_mx8, h_x_mx8_cpu.size());
    std::printf("  %-36s %s\n", "MXFP8 quantize bytes CPU vs GPU", h_x_mx8_cpu == h_x_mx8_gpu ? "exact" : "DIFFER");
    if (h_x_mx8_cpu != h_x_mx8_gpu) ++g_fail;

    std::vector<float> y_cpu(static_cast<size_t>(T) * kNOut, 0.0f);
    for (int t = 0; t < T; ++t) {
        const uint8_t* xr = h_x_mx8_cpu.data() + static_cast<size_t>(t) * row_mx8_b;
        for (int r = 0; r < kNOut; ++r) {
            const uint8_t* wr = h_w_mx8.data() + static_cast<size_t>(r) * row_mx8_b;
            float acc = 0.0f;
            for (int g = 0; g < kNIn / 128; ++g) {
                const uint8_t* ws = wr + g * 132;
                const uint8_t* xs = xr + g * 132;
                for (int sub = 0; sub < 4; ++sub) {
                    const float sc = ue8m0_to_f32_ref(ws[sub]) * ue8m0_to_f32_ref(xs[sub]);
                    float s = 0.0f;
                    for (int i = 0; i < 32; ++i) s += e4m3_to_f32_ref(ws[4 + sub * 32 + i]) * e4m3_to_f32_ref(xs[4 + sub * 32 + i]);
                    acc += sc * s;
                }
            }
            y_cpu[static_cast<size_t>(t) * kNOut + r] = acc;
        }
    }
    const std::vector<float> y_gpu = download(d_y, y_cpu.size());
    report("native_mxfp8_a8_mmvq (CPU vs GPU)", compare(y_gpu, y_cpu, 1e-4, 1e-5), 1e-4, 1e-5);

    // 2. Grouped MXFP4 x MXFP8 W1+ReLU2+W2 parity vs CPU exact MXFP4xMXFP8.
    const size_t w1_row = static_cast<size_t>(kH / 32) * 17;
    const size_t w2_row = static_cast<size_t>(kFF / 32) * 17;
    const size_t w1_bytes = static_cast<size_t>(kFF) * w1_row;
    const size_t w2_bytes = static_cast<size_t>(kH) * w2_row;
    std::vector<uint8_t> blob(w1_bytes + w2_bytes);
    for (uint8_t& b : blob) b = static_cast<uint8_t>(rng() & 0xFFu);
    for (int r = 0; r < kFF; ++r)
        for (int b = 0; b < kH / 32; ++b) blob[r * w1_row + b * 17] = static_cast<uint8_t>(120 + (rng() % 12));
    for (int r = 0; r < kH; ++r)
        for (int b = 0; b < kFF / 32; ++b) blob[w1_bytes + r * w2_row + b * 17] = static_cast<uint8_t>(120 + (rng() % 12));

    std::vector<float> lat_in(static_cast<size_t>(T) * kH);
    for (float& v : lat_in) v = dist(rng);
    const size_t x_mx8_row = static_cast<size_t>(kH / 128) * 132;
    const size_t h_mx8_row = static_cast<size_t>(kFF / 128) * 132;
    std::vector<uint8_t> x_mx8(static_cast<size_t>(T) * x_mx8_row);
    for (int t = 0; t < T; ++t) quantize_mxfp8_cpu_ref(lat_in.data() + static_cast<size_t>(t) * kH, kH, x_mx8.data() + static_cast<size_t>(t) * x_mx8_row);

    static constexpr float kE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    std::vector<float> lat_cpu(static_cast<size_t>(T) * kH, 0.0f);
    std::vector<float> h_tmp(kFF);
    std::vector<uint8_t> h_mx8(h_mx8_row);
    for (int t = 0; t < T; ++t) {
        const uint8_t* xr = x_mx8.data() + static_cast<size_t>(t) * x_mx8_row;
        for (int r = 0; r < kFF; ++r) {
            const uint8_t* wr = blob.data() + static_cast<size_t>(r) * w1_row;
            float acc = 0.0f;
            for (int b = 0; b < kH / 32; ++b) {
                const uint8_t* wb = wr + b * 17;
                const uint8_t* xs = xr + (b >> 2) * 132;
                const int sub = b & 3;
                float s = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t q = wb[1 + i];
                    s += kE2M1[q & 0xF] * e4m3_to_f32_ref(xs[4 + sub * 32 + i]);
                    s += kE2M1[q >> 4] * e4m3_to_f32_ref(xs[4 + sub * 32 + i + 16]);
                }
                acc += (ue8m0_to_f32_ref(wb[0]) * ue8m0_to_f32_ref(xs[sub])) * s;
            }
            float val = 0.0f;
            if (acc > 0.0f) { float c = kClamp * std::tanh(acc / kClamp); val = c * c; }
            h_tmp[r] = val;
        }
        quantize_mxfp8_cpu_ref(h_tmp.data(), kFF, h_mx8.data());
        for (int r = 0; r < kH; ++r) {
            const uint8_t* wr = blob.data() + w1_bytes + static_cast<size_t>(r) * w2_row;
            float acc = 0.0f;
            for (int b = 0; b < kFF / 32; ++b) {
                const uint8_t* wb = wr + b * 17;
                const uint8_t* xs = h_mx8.data() + (b >> 2) * 132;
                const int sub = b & 3;
                float s = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t q = wb[1 + i];
                    s += kE2M1[q & 0xF] * e4m3_to_f32_ref(xs[4 + sub * 32 + i]);
                    s += kE2M1[q >> 4] * e4m3_to_f32_ref(xs[4 + sub * 32 + i + 16]);
                }
                acc += (ue8m0_to_f32_ref(wb[0]) * ue8m0_to_f32_ref(xs[sub])) * s;
            }
            lat_cpu[static_cast<size_t>(t) * kH + r] = 0.75f * acc;
        }
    }

    uint8_t* d_blob = dalloc<uint8_t>(blob.size());
    float* d_lin = dalloc<float>(lat_in.size());
    uint8_t* d_xmx = dalloc<uint8_t>(x_mx8.size());
    uint8_t* d_hmx = dalloc<uint8_t>(static_cast<size_t>(T) * h_mx8_row);
    float* d_lout = dalloc<float>(lat_cpu.size());
    const void** d_gblobs = dalloc<const void*>(1);
    int32_t* d_goff = dalloc<int32_t>(2);
    int32_t* d_gtok = dalloc<int32_t>(static_cast<size_t>(T));
    float* d_gw = dalloc<float>(static_cast<size_t>(T));
    upload(d_blob, blob);
    upload(d_lin, lat_in);
    const void* hb = d_blob;
    ck(cudaMemcpy(d_gblobs, &hb, sizeof(hb), cudaMemcpyHostToDevice), "blob ptr");
    std::vector<int32_t> goff = {0, T};
    std::vector<int32_t> gtok(static_cast<size_t>(T));
    std::vector<float> gw(static_cast<size_t>(T), 0.75f);
    for (int t = 0; t < T; ++t) gtok[static_cast<size_t>(t)] = t;
    upload(d_goff, goff);
    upload(d_gtok, gtok);
    upload(d_gw, gw);
    ck(cudaMemset(d_lout, 0, lat_cpu.size() * sizeof(float)), "zero lout");
    moengine::kernels::native_quantize_mxfp8(d_lin, d_xmx, kH, T, stream);
    K::mxfp4_expert_w1_grouped_mxfp8(d_xmx, d_gblobs, d_goff, d_gtok, d_hmx, 1, kH, kFF, kClamp, stream);
    K::mxfp4_expert_w2_grouped_mxfp8(d_hmx, d_gblobs, d_goff, d_gtok, d_gw, d_lout, 1, kH, kFF, w1_bytes, stream);
    ck(cudaStreamSynchronize(stream), "mxfp4 mxfp8 expert");
    const std::vector<float> lat_gpu = download(d_lout, lat_cpu.size());
    report("mxfp4_expert_grouped_mxfp8 (CPU vs GPU)", compare(lat_gpu, lat_cpu, 2e-2, 2e-3), 2e-2, 2e-3);

    // 2b. Bit-exact CPU AVX2 vs GPU grouped MXFP4 x MXFP8 (out_slots path + FP64-guarded tanh):
    // verifies moving an expert between CPU and GPU changes 0 bits of the unweighted expert row.
    if (cpu::cpu_avx2_ok()) {
        std::vector<float> avx_o(static_cast<size_t>(T) * kH, 0.0f);
        std::vector<float> avx_h(static_cast<size_t>(T) * kFF, 0.0f);
        std::vector<uint8_t> avx_hq(static_cast<size_t>(T) * h_mx8_row);
        std::vector<const void*> ap(static_cast<size_t>(T));
        std::vector<float*> hp(static_cast<size_t>(T)), op(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) {
            ap[static_cast<size_t>(t)] = x_mx8.data() + static_cast<size_t>(t) * x_mx8_row;
            hp[static_cast<size_t>(t)] = avx_h.data() + static_cast<size_t>(t) * kFF;
            op[static_cast<size_t>(t)] = avx_o.data() + static_cast<size_t>(t) * kH;
        }
        cpu::mxfp4_mxfp8_rows_avx2(blob.data(), w1_row, kH, ap.data(), T, hp.data(), 0, kFF);
        for (int t = 0; t < T; ++t) {
            float* hr = hp[static_cast<size_t>(t)];
            for (int r = 0; r < kFF; ++r) {
                if (hr[r] > 0.0f) {
                    const float c = static_cast<float>(static_cast<double>(kClamp) *
                                                       std::tanh(static_cast<double>(hr[r]) *
                                                                 static_cast<double>(1.0f / kClamp)));
                    hr[r] = c * c;
                } else {
                    hr[r] = 0.0f;
                }
            }
            quantize_mxfp8_cpu_ref(hr, kFF, avx_hq.data() + static_cast<size_t>(t) * h_mx8_row);
            ap[static_cast<size_t>(t)] = avx_hq.data() + static_cast<size_t>(t) * h_mx8_row;
        }
        cpu::mxfp4_mxfp8_rows_avx2(blob.data() + w1_bytes, w2_row, kFF, ap.data(), T, op.data(), 0, kH);

        float* d_slots = dalloc<float>(avx_o.size());
        int32_t* d_gslots = dalloc<int32_t>(static_cast<size_t>(T));
        upload(d_gslots, gtok);
        ck(cudaMemset(d_slots, 0, avx_o.size() * sizeof(float)), "zero slots");
        K::mxfp4_expert_w2_grouped_mxfp8(d_hmx, d_gblobs, d_goff, d_gtok, d_gw, d_lout, 1, kH, kFF, w1_bytes, stream,
                                         nullptr, d_gslots, d_slots);
        ck(cudaStreamSynchronize(stream), "gpu slots w2");
        const std::vector<float> gpu_slots = download(d_slots, avx_o.size());
        const bool bit_exact = (std::memcmp(gpu_slots.data(), avx_o.data(), avx_o.size() * sizeof(float)) == 0);
        const Diff d_exact = compare(gpu_slots, avx_o, 0.0, 0.0);
        std::printf("  %-36s max_abs=%.3e bit_exact=%s %s\n", "mxfp4_mxfp8 AVX2 vs GPU out_slots",
                    d_exact.max_abs, bit_exact ? "yes" : "NO", bit_exact ? "ok" : "FAIL");
        if (!bit_exact) ++g_fail;
        cudaFree(d_slots);
        cudaFree(d_gslots);
    }

    // 3. Wide-residual RMSNorm BF16 rounding check: output must have zero lower-16 mantissa bits.
    constexpr int kDim = 256;
    std::vector<float> streams_h(3 * kDim), logits_h = {0.1f, -0.3f, 0.5f}, norm_h(kDim, 1.13f);
    for (float& v : streams_h) v = dist(rng);
    float* d_st = dalloc<float>(streams_h.size());
    float* d_rl = dalloc<float>(logits_h.size());
    float* d_nw = dalloc<float>(norm_h.size());
    float* d_wr = dalloc<float>(kDim);
    upload(d_st, streams_h);
    upload(d_rl, logits_h);
    upload(d_nw, norm_h);
    K::wide_residual_read_rmsnorm(d_st, d_rl, d_nw, d_wr, 1, kDim, 3, 1e-5f, stream, false);
    ck(cudaStreamSynchronize(stream), "wide_residual_read_rmsnorm");
    const std::vector<float> wr_out = download(d_wr, kDim);
    size_t non_bf16 = 0;
    for (float v : wr_out) {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        if ((u & 0xFFFFu) != 0u) ++non_bf16;
    }
    std::printf("  %-36s %s (%zu non-bf16)\n", "wide_residual_read_rmsnorm bf16 out", non_bf16 == 0 ? "ok" : "FAIL", non_bf16);
    if (non_bf16 != 0) ++g_fail;

    cudaFree(d_x); cudaFree(d_x_mx8); cudaFree(d_w_mx8); cudaFree(d_y);
    cudaFree(d_blob); cudaFree(d_lin); cudaFree(d_xmx); cudaFree(d_hmx); cudaFree(d_lout);
    cudaFree(d_gblobs); cudaFree(d_goff); cudaFree(d_gtok); cudaFree(d_gw);
    cudaFree(d_st); cudaFree(d_rl); cudaFree(d_nw); cudaFree(d_wr);
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        std::printf("SKIP: cannot select CUDA device 0\n");
        return 77;
    }
    if (!cpu::mxfp4_256_fits(kH, kFF)) {
        std::printf("SKIP: CPU has no MXFP4 256-bit kernel\n");
        return 77;
    }

    run_case("random case 0", 0x2301u, 3);
    run_case("random case 1", 0x2302u, 1);
    run_staged_case("staged mixed hits/misses", 0x2311u, 1, 10, false);
    run_staged_case("staged mixed hits/misses T3", 0x2312u, 3, 10, false);
    run_staged_case("staged all CPU misses", 0x2313u, 2, 10, true);
    run_mxfp8_decode_parity(0x2387u, 1);
    run_mxfp8_decode_parity(0x2388u, 4);
    // Dense MXFP8 x MXFP8 dispatch coverage: column counts and shapes that hit every warp/row-tile arm.
    run_mxfp8_dense_parity(0x2389u, 8, 512, 256);
    run_mxfp8_dense_parity(0x238au, 16, 512, 256);
    run_mxfp8_dense_parity(0x238bu, 32, 512, 256);
    run_mxfp8_dense_parity(0x238cu, 1, 4096, 256);    // narrow 32-warp, 8 rows/block
    run_mxfp8_dense_parity(0x238du, 16, 4096, 1024);  // wide 32-warp, 2 column tiles
    run_mxfp8_dense_parity(0x238eu, 16, 3072, 1024);  // mid 16-warp
    run_mxfp8_dense_parity(0x238fu, 48, 3072, 1024);  // 4-column tiles, partial last tile

    if (g_fail != 0) {
        std::printf("NEMOCHONK EXPERT PARITY: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("NEMOCHONK EXPERT PARITY: ok\n");
    return 0;
}
