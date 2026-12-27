// tests/models/nemochonk/dsa_kernels_parity.cpp - parity for the nemochonk DSA kernels against CPU double-precision
// references: per-128 pow2-scaled FP8 E4M3 KV/indexer caches, the BF16 MTP KV cache, the coalesced indexer scorer,
// deterministic lowest-position top-k selection (single-block and multi-block), split-K/non-split sparse MQA and the
// graph-capturable dpos variants. Also checks batch/position invariance. Exits 77 when no CUDA/sm_120 device exists.
#include "models/nemochonk/cache_layout.hpp"
#include "models/nemochonk/kernels/dsa_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace dsa = moengine::models::nemochonk::kernels;
namespace nm = moengine::models::nemochonk;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

struct Lcg {
    unsigned long long s = 1442695040888963407ull;
    unsigned int next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<unsigned int>(s >> 33);
    }
    float unit() { return static_cast<float>(next() & 0xffffffu) / 8388608.0f * 2.0f - 1.0f; }
};

template <typename T>
T* d_alloc(size_t count) {
    void* p = nullptr;
    if (count == 0) return nullptr;
    if (cudaMalloc(&p, count * sizeof(T)) != cudaSuccess) {
        std::printf("FAIL: cudaMalloc\n");
        std::exit(1);
    }
    return static_cast<T*>(p);
}

uint8_t* d_alloc_bytes(size_t bytes) { return d_alloc<uint8_t>(bytes); }

float e4m3_to_float(uint8_t b) {
    const int sign = b >> 7;
    const int exp = (b >> 3) & 15;
    const int mant = b & 7;
    if (exp == 15 && mant == 7) return 0.0f;
    const float v = (exp == 0) ? std::ldexp(static_cast<float>(mant) / 8.0f, 1 - 7)
                               : std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
    return sign ? -v : v;
}

float pow2_scale_cpu(float amax) {
    const float s = amax / 448.0f;
    if (s == 0.0f) return 0.0f;
    uint32_t b = 0;
    std::memcpy(&b, &s, sizeof(b));
    const uint32_t u = (b + 0x7FFFFFu) & 0x7F800000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// Round-to-nearest-even float to E4M3, saturating at +/-448 (matches __nv_cvt_float_to_fp8 SATFINITE).
uint8_t float_to_e4m3_rne(float x) {
    int sign = 0;
    if (std::signbit(x)) {
        sign = 1;
        x = -x;
    }
    if (x > 448.0f) x = 448.0f;
    if (x == 0.0f) return static_cast<uint8_t>(sign << 7);
    int e = 0;
    const float m = std::frexp(x, &e);
    int exp = e + 6;  // bias 7, frexp exponent range
    if (exp <= 0) {
        int mant = static_cast<int>(std::nearbyintf(x * 512.0f));
        if (mant >= 8) return static_cast<uint8_t>((sign << 7) | (1u << 3));
        return static_cast<uint8_t>((sign << 7) | static_cast<uint32_t>(mant & 7));
    }
    const float frac = m * 2.0f - 1.0f;
    int mant = static_cast<int>(std::nearbyintf(frac * 8.0f));
    if (mant == 8) {
        mant = 0;
        ++exp;
    }
    if (exp >= 16) return static_cast<uint8_t>((sign << 7) | (15u << 3) | 6u);
    if (exp == 15 && mant == 7) mant = 6;  // 0x7f is NaN; saturate to 448
    return static_cast<uint8_t>((sign << 7) | (static_cast<uint32_t>(exp) << 3) | static_cast<uint32_t>(mant));
}

uint16_t float_to_bf16_cpu(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_float_cpu(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Quantize one row of `dim` values in 128-element groups to E4M3 codes [dim] plus fp32 scales [groups].
void cpu_quant_fp8_row(const float* src, int dim, std::vector<uint8_t>& codes, std::vector<float>& scales) {
    const int groups = (dim + 127) / 128;
    codes.assign(static_cast<size_t>(dim), 0);
    scales.assign(static_cast<size_t>(groups), 0.0f);
    for (int g = 0; g < groups; ++g) {
        const int base = g * 128;
        const int count = std::min(128, dim - base);
        float amax = 0.0f;
        for (int i = 0; i < count; ++i) amax = std::max(amax, std::fabs(src[base + i]));
        const float s = pow2_scale_cpu(amax);
        const float inv = s == 0.0f ? 0.0f : 1.0f / s;
        for (int i = 0; i < count; ++i)
            codes[static_cast<size_t>(base + i)] = float_to_e4m3_rne(src[base + i] * inv);
        scales[static_cast<size_t>(g)] = s;
    }
}

void cpu_quant_deq_fp8(const float* src, int dim, std::vector<float>& deq) {
    std::vector<uint8_t> codes;
    std::vector<float> scales;
    cpu_quant_fp8_row(src, dim, codes, scales);
    deq.resize(static_cast<size_t>(dim));
    for (int d = 0; d < dim; ++d)
        deq[static_cast<size_t>(d)] = e4m3_to_float(codes[static_cast<size_t>(d)]) * scales[static_cast<size_t>(d / 128)];
}

void cpu_idx_row(const float* src, int idx_dim, std::vector<uint8_t>& row) {
    std::vector<uint8_t> codes;
    std::vector<float> scales;
    cpu_quant_fp8_row(src, idx_dim, codes, scales);
    row.assign(nm::dsa_idx_row_bytes(idx_dim), 0);
    std::memcpy(row.data(), codes.data(), codes.size());
    std::memcpy(row.data() + idx_dim, scales.data(), scales.size() * sizeof(float));
}

void cpu_fp8_kv_row(const float* k, const float* v, int head_dim, std::vector<uint8_t>& row) {
    std::vector<uint8_t> kc, vc;
    std::vector<float> ks, vs;
    cpu_quant_fp8_row(k, head_dim, kc, ks);
    cpu_quant_fp8_row(v, head_dim, vc, vs);
    row.assign(nm::dsa_kv_row_bytes(head_dim, false), 0);
    std::memcpy(row.data(), kc.data(), kc.size());
    std::memcpy(row.data() + head_dim, vc.data(), vc.size());
    float* scores = reinterpret_cast<float*>(row.data() + 2 * head_dim);
    for (size_t g = 0; g < ks.size(); ++g) scores[g] = ks[g];
    for (size_t g = 0; g < vs.size(); ++g) scores[ks.size() + g] = vs[g];
}

void cpu_bf16_kv_row(const float* k, const float* v, int head_dim, std::vector<uint8_t>& row) {
    row.assign(nm::dsa_kv_row_bytes(head_dim, true), 0);
    uint16_t* dst = reinterpret_cast<uint16_t*>(row.data());
    for (int d = 0; d < head_dim; ++d) dst[d] = float_to_bf16_cpu(k[d]);
    for (int d = 0; d < head_dim; ++d) dst[head_dim + d] = float_to_bf16_cpu(v[d]);
}

void cpu_scores_ref(const float* q_t, const float* w_t, const std::vector<float>& k_deq, int cur_len, int n_heads,
                    int idx_dim, float w_scale, std::vector<double>& out) {
    std::vector<float> q_deq(static_cast<size_t>(n_heads) * idx_dim);
    for (int h = 0; h < n_heads; ++h) {
        std::vector<float> deq;
        cpu_quant_deq_fp8(q_t + static_cast<size_t>(h) * idx_dim, idx_dim, deq);
        std::memcpy(q_deq.data() + static_cast<size_t>(h) * idx_dim, deq.data(), deq.size() * sizeof(float));
    }
    out.resize(static_cast<size_t>(cur_len));
    for (int j = 0; j < cur_len; ++j) {
        const float* krow = k_deq.data() + static_cast<size_t>(j) * idx_dim;
        double total = 0.0;
        for (int h = 0; h < n_heads; ++h) {
            const float* qh = q_deq.data() + static_cast<size_t>(h) * idx_dim;
            double dot = 0.0;
            for (int d = 0; d < idx_dim; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(krow[d]);
            const double relu = dot > 0.0 ? dot : 0.0;
            total += relu * (static_cast<double>(w_t[h]) * static_cast<double>(w_scale));
        }
        out[static_cast<size_t>(j)] = total;
    }
}

std::vector<int> cpu_topk_ref(const std::vector<double>& scores, int topk) {
    std::vector<int> idx(scores.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        if (scores[static_cast<size_t>(a)] != scores[static_cast<size_t>(b)])
            return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
        return a < b;
    });
    idx.resize(static_cast<size_t>(topk));
    std::sort(idx.begin(), idx.end());
    return idx;
}

bool same_index_set(const int32_t* got, int n, const std::vector<int>& ref) {
    if (n != static_cast<int>(ref.size())) return false;
    for (int i = 0; i < n; ++i)
        if (got[i] < 0) return false;
    std::vector<int32_t> sorted(got, got + n);
    std::sort(sorted.begin(), sorted.end());
    for (int i = 0; i < n; ++i)
        if (sorted[static_cast<size_t>(i)] != ref[static_cast<size_t>(i)]) return false;
    return true;
}

void run_indexer_case(int cur_len, int topk, Lcg& rng) {
    const int n_heads = 4;
    const int idx_dim = 128;
    const int T = 2;
    const int max_ctx = cur_len;
    const int pos0 = cur_len - T;
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_dim * n_heads));

    std::vector<float> k_float(static_cast<size_t>(cur_len) * idx_dim);
    for (auto& v : k_float) v = 0.1f + 0.9f * (rng.unit() * 0.5f + 0.5f);
    std::vector<uint8_t> k_cache(static_cast<size_t>(cur_len) * nm::dsa_idx_row_bytes(idx_dim));
    for (int j = 0; j < cur_len; ++j) {
        std::vector<uint8_t> row;
        cpu_idx_row(k_float.data() + static_cast<size_t>(j) * idx_dim, idx_dim, row);
        std::memcpy(k_cache.data() + static_cast<size_t>(j) * row.size(), row.data(), row.size());
    }
    std::vector<float> k_deq(static_cast<size_t>(cur_len) * idx_dim);
    for (int j = 0; j < cur_len; ++j) {
        std::vector<float> deq;
        cpu_quant_deq_fp8(k_float.data() + static_cast<size_t>(j) * idx_dim, idx_dim, deq);
        std::memcpy(k_deq.data() + static_cast<size_t>(j) * idx_dim, deq.data(), deq.size() * sizeof(float));
    }
    std::vector<float> q(static_cast<size_t>(T) * n_heads * idx_dim);
    std::vector<float> w(static_cast<size_t>(T) * n_heads);
    for (auto& v : q) v = 0.1f + 0.9f * (rng.unit() * 0.5f + 0.5f);
    for (auto& v : w) v = 0.1f + 0.9f * (rng.unit() * 0.5f + 0.5f);

    uint8_t* d_cache = d_alloc_bytes(k_cache.size());
    float* d_k_all = d_alloc<float>(k_float.size());
    float* d_q = d_alloc<float>(q.size());
    float* d_w = d_alloc<float>(w.size());
    float* d_scores = d_alloc<float>(static_cast<size_t>(dsa::kDsaScoreBatch) * max_ctx);
    uint32_t* d_sel = d_alloc<uint32_t>(dsa::dsa_select_scratch_words());
    int32_t* d_topk_batch = d_alloc<int32_t>(static_cast<size_t>(T) * topk);
    int32_t* d_topk_lone = d_alloc<int32_t>(topk);
    int* d_cnt_batch = d_alloc<int>(T);
    int* d_cnt_lone = d_alloc<int>(1);

    cudaMemcpy(d_k_all, k_float.data(), k_float.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice);
    dsa::dsa_indexer_append_only(d_k_all, d_cache, cur_len, 0, idx_dim, 0);
    check(cudaGetLastError() == cudaSuccess, "indexer append-only launches");
    check(cudaDeviceSynchronize() == cudaSuccess, "indexer append-only runs");
    std::vector<uint8_t> got_cache(k_cache.size());
    cudaMemcpy(got_cache.data(), d_cache, k_cache.size(), cudaMemcpyDeviceToHost);
    check(got_cache == k_cache, "scaled FP8 indexer cache rows match CPU layout");

    // A lone token at position cur_len-1, using the same query/weight/cache row as batch token 1.
    const int lone_pos = cur_len - 1;
    dsa::dsa_indexer_append_and_topk(d_q + static_cast<size_t>(n_heads) * idx_dim,
                                     d_k_all + static_cast<size_t>(lone_pos) * idx_dim, d_w + n_heads, d_cache,
                                     d_scores, d_sel, d_topk_lone, d_cnt_lone, 1, lone_pos, max_ctx, n_heads,
                                     idx_dim, topk, 0);
    check(cudaGetLastError() == cudaSuccess, "indexer lone launches");
    check(cudaDeviceSynchronize() == cudaSuccess, "indexer lone runs");
    std::vector<float> lone_scores(max_ctx);
    std::vector<int32_t> lone_topk(topk);
    int lone_cnt = 0;
    cudaMemcpy(lone_scores.data(), d_scores, static_cast<size_t>(max_ctx) * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(lone_topk.data(), d_topk_lone, static_cast<size_t>(topk) * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lone_cnt, d_cnt_lone, sizeof(int), cudaMemcpyDeviceToHost);

    // The same token as token 1 of a two-token batch at positions cur_len-2 and cur_len-1.
    dsa::dsa_indexer_append_and_topk(d_q, d_k_all + static_cast<size_t>(pos0) * idx_dim, d_w, d_cache, d_scores,
                                     d_sel, d_topk_batch, d_cnt_batch, T, pos0, max_ctx, n_heads, idx_dim, topk, 0);
    check(cudaGetLastError() == cudaSuccess, "indexer batch launches");
    check(cudaDeviceSynchronize() == cudaSuccess, "indexer batch runs");
    std::vector<float> batch_scores(static_cast<size_t>(T) * max_ctx);
    std::vector<int32_t> batch_topk(static_cast<size_t>(T) * topk);
    std::vector<int> batch_cnt(T);
    cudaMemcpy(batch_scores.data(), d_scores, batch_scores.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(batch_topk.data(), d_topk_batch, batch_topk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(batch_cnt.data(), d_cnt_batch, static_cast<size_t>(T) * sizeof(int), cudaMemcpyDeviceToHost);

    for (int t = 0; t < T; ++t) {
        const int cur_len_t = pos0 + t + 1;
        std::vector<double> ref;
        cpu_scores_ref(q.data() + static_cast<size_t>(t) * n_heads * idx_dim,
                       w.data() + static_cast<size_t>(t) * n_heads, k_deq, cur_len_t, n_heads, idx_dim, w_scale, ref);

        double max_abs = 0.0, max_rel = 0.0, max_ref = 0.0;
        for (int j = 0; j < cur_len_t; ++j) {
            const double a = batch_scores[static_cast<size_t>(t) * max_ctx + j];
            const double b = ref[static_cast<size_t>(j)];
            const double d = std::fabs(a - b);
            max_abs = std::max(max_abs, d);
            max_ref = std::max(max_ref, std::fabs(b));
            if (std::fabs(b) > 1e-3) max_rel = std::max(max_rel, d / std::fabs(b));
        }
        std::printf("indexer cur_len=%-5d topk=%-4d t=%d: score max_abs %.2e max_rel %.2e\n", cur_len, topk, t,
                    max_abs, max_rel);
        check(max_abs < 1e-4 * (1.0 + max_ref), "indexer scores match CPU double reference");
        check(batch_cnt[static_cast<size_t>(t)] == topk, "indexer token select yields topk indices");
        const std::vector<int> ref_topk = cpu_topk_ref(ref, topk);
        check(same_index_set(batch_topk.data() + static_cast<size_t>(t) * topk, topk, ref_topk),
              "indexer top-k set matches CPU double reference");
    }

    double lone_score_diff = 0.0;
    for (int j = 0; j < cur_len; ++j) {
        lone_score_diff = std::max(
            lone_score_diff,
            std::fabs(static_cast<double>(lone_scores[static_cast<size_t>(j)]) -
                      static_cast<double>(batch_scores[static_cast<size_t>(max_ctx) + j])));
    }
    std::vector<int32_t> batch_row1(batch_topk.begin() + topk, batch_topk.begin() + 2 * topk);
    std::sort(batch_row1.begin(), batch_row1.end());
    std::vector<int32_t> lone_sorted = lone_topk;
    std::sort(lone_sorted.begin(), lone_sorted.end());
    std::printf("indexer cur_len=%-5d lone token: score diff %.2e, topk same %d, count %d\n", cur_len,
                lone_score_diff, static_cast<int>(batch_row1 == lone_sorted), lone_cnt);
    check(lone_score_diff == 0.0, "indexer scores are batch/position independent");
    check(batch_row1 == lone_sorted && lone_cnt == topk, "indexer top-k set is batch/position independent");

    cudaFree(d_cache);
    cudaFree(d_k_all);
    cudaFree(d_q);
    cudaFree(d_w);
    cudaFree(d_scores);
    cudaFree(d_sel);
    cudaFree(d_topk_batch);
    cudaFree(d_topk_lone);
    cudaFree(d_cnt_batch);
    cudaFree(d_cnt_lone);
}

void run_indexer_wide_case(Lcg& rng) {
    const int n_heads = 4;
    const int idx_dim = 128;
    const int T = 2;
    const int cur_len = 256;
    const int topk = 64;
    const int max_ctx = cur_len;
    const int pos0 = cur_len - T;
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_dim * n_heads));

    std::vector<float> k_float(static_cast<size_t>(cur_len) * idx_dim);
    for (int j = 0; j < cur_len; ++j) {
        const float mag = (j % 2 == 0) ? 1200.0f : 1e-4f;
        for (int d = 0; d < idx_dim; ++d)
            k_float[static_cast<size_t>(j) * idx_dim + d] = mag * (0.55f + 0.35f * std::fabs(rng.unit()));
    }
    std::vector<float> k_deq(static_cast<size_t>(cur_len) * idx_dim);
    for (int j = 0; j < cur_len; ++j) {
        std::vector<float> deq;
        cpu_quant_deq_fp8(k_float.data() + static_cast<size_t>(j) * idx_dim, idx_dim, deq);
        std::memcpy(k_deq.data() + static_cast<size_t>(j) * idx_dim, deq.data(), deq.size() * sizeof(float));
    }
    std::vector<float> q(static_cast<size_t>(T) * n_heads * idx_dim);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < n_heads; ++h) {
            const float mag = (h % 2 == 0) ? 1200.0f : 1e-4f;
            for (int d = 0; d < idx_dim; ++d)
                q[(static_cast<size_t>(t) * n_heads + h) * idx_dim + d] =
                    mag * (0.55f + 0.35f * std::fabs(rng.unit()));
        }
    std::vector<float> w(static_cast<size_t>(T) * n_heads);
    for (auto& v : w) v = 0.1f + 0.9f * (rng.unit() * 0.5f + 0.5f);

    uint8_t* d_cache = d_alloc_bytes(static_cast<size_t>(cur_len) * nm::dsa_idx_row_bytes(idx_dim));
    float* d_k_all = d_alloc<float>(k_float.size());
    float* d_q = d_alloc<float>(q.size());
    float* d_w = d_alloc<float>(w.size());
    float* d_scores = d_alloc<float>(static_cast<size_t>(dsa::kDsaScoreBatch) * max_ctx);
    uint32_t* d_sel = d_alloc<uint32_t>(dsa::dsa_select_scratch_words());
    int32_t* d_topk = d_alloc<int32_t>(static_cast<size_t>(T) * topk);
    int* d_cnt = d_alloc<int>(T);

    cudaMemcpy(d_k_all, k_float.data(), k_float.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice);
    dsa::dsa_indexer_append_only(d_k_all, d_cache, cur_len, 0, idx_dim, 0);
    dsa::dsa_indexer_append_and_topk(d_q, d_k_all + static_cast<size_t>(pos0) * idx_dim, d_w, d_cache, d_scores,
                                     d_sel, d_topk, d_cnt, T, pos0, max_ctx, n_heads, idx_dim, topk, 0);
    check(cudaGetLastError() == cudaSuccess, "wide indexer launches");
    check(cudaDeviceSynchronize() == cudaSuccess, "wide indexer runs");
    std::vector<float> scores(static_cast<size_t>(T) * max_ctx);
    cudaMemcpy(scores.data(), d_scores, scores.size() * sizeof(float), cudaMemcpyDeviceToHost);

    double max_abs = 0.0, max_rel = 0.0, max_ref = 0.0;
    for (int t = 0; t < T; ++t) {
        std::vector<double> ref;
        cpu_scores_ref(q.data() + static_cast<size_t>(t) * n_heads * idx_dim,
                       w.data() + static_cast<size_t>(t) * n_heads, k_deq, pos0 + t + 1, n_heads, idx_dim, w_scale,
                       ref);
        for (int j = 0; j < pos0 + t + 1; ++j) {
            const double a = scores[static_cast<size_t>(t) * max_ctx + j];
            const double b = ref[static_cast<size_t>(j)];
            const double d = std::fabs(a - b);
            max_abs = std::max(max_abs, d);
            max_ref = std::max(max_ref, std::fabs(b));
            if (std::fabs(b) > 1e-3) max_rel = std::max(max_rel, d / std::fabs(b));
        }
    }
    std::printf("indexer wide-range (>448 and 1e-4): max_abs %.2e max_rel %.2e max_ref %.2e\n", max_abs, max_rel,
                max_ref);
    check(max_abs < 1e-4 * (1.0 + max_ref), "wide-range indexer scores max_abs matches CPU double reference");
    check(max_rel < 1e-4, "wide-range indexer scores max_rel matches CPU double reference");

    cudaFree(d_cache);
    cudaFree(d_k_all);
    cudaFree(d_q);
    cudaFree(d_w);
    cudaFree(d_scores);
    cudaFree(d_sel);
    cudaFree(d_topk);
    cudaFree(d_cnt);
}

void run_topk_tie_case(int cur_len, int topk) {
    const int n_heads = 4;
    const int idx_dim = 128;
    const int T = 1;
    const int max_ctx = cur_len;
    const int pos0 = cur_len - 1;
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_dim * n_heads));

    std::vector<float> k_float(static_cast<size_t>(cur_len) * idx_dim, 0.5f);
    std::vector<float> q(static_cast<size_t>(T) * n_heads * idx_dim, 0.25f);
    std::vector<float> w(static_cast<size_t>(T) * n_heads, 0.75f);

    uint8_t* d_cache = d_alloc_bytes(static_cast<size_t>(cur_len) * nm::dsa_idx_row_bytes(idx_dim));
    float* d_k_all = d_alloc<float>(k_float.size());
    float* d_q = d_alloc<float>(q.size());
    float* d_w = d_alloc<float>(w.size());
    float* d_scores = d_alloc<float>(static_cast<size_t>(dsa::kDsaScoreBatch) * max_ctx);
    uint32_t* d_sel = d_alloc<uint32_t>(dsa::dsa_select_scratch_words());
    int32_t* d_topk = d_alloc<int32_t>(topk);
    int* d_cnt = d_alloc<int>(T);

    cudaMemcpy(d_k_all, k_float.data(), k_float.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice);
    dsa::dsa_indexer_append_only(d_k_all, d_cache, cur_len, 0, idx_dim, 0);
    std::vector<int32_t> got(topk), got2(topk);
    for (int rep = 0; rep < 2; ++rep) {
        dsa::dsa_indexer_append_and_topk(d_q, d_k_all + static_cast<size_t>(pos0) * idx_dim, d_w, d_cache, d_scores,
                                         d_sel, d_topk, d_cnt, T, pos0, max_ctx, n_heads, idx_dim, topk, 0);
        check(cudaGetLastError() == cudaSuccess, "tie topk launches");
        check(cudaDeviceSynchronize() == cudaSuccess, "tie topk runs");
        if (rep == 0) {
            cudaMemcpy(got.data(), d_topk, static_cast<size_t>(topk) * sizeof(int32_t), cudaMemcpyDeviceToHost);
        } else {
            cudaMemcpy(got2.data(), d_topk, static_cast<size_t>(topk) * sizeof(int32_t), cudaMemcpyDeviceToHost);
        }
    }
    bool lowest_order = true;
    for (int i = 0; i < topk; ++i) lowest_order = lowest_order && got[static_cast<size_t>(i)] == i;
    std::printf("topk tie cur_len=%d topk=%d: deterministic=%d lowest-order=%d\n", cur_len, topk,
                static_cast<int>(got == got2), static_cast<int>(lowest_order));
    check(got == got2, "tied top-k selection is deterministic");
    check(lowest_order, "tied top-k selection takes the lowest positions in order");

    cudaFree(d_cache);
    cudaFree(d_k_all);
    cudaFree(d_q);
    cudaFree(d_w);
    cudaFree(d_scores);
    cudaFree(d_sel);
    cudaFree(d_topk);
    cudaFree(d_cnt);
}

void run_topk_long_batch_case(int cur_len, int topk, int T) {
    const int n_heads = 4;
    const int idx_dim = 128;
    const int max_ctx = cur_len;
    const int pos0 = cur_len - T;
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_dim * n_heads));

    std::vector<float> k_float(static_cast<size_t>(cur_len) * idx_dim, 0.5f);
    std::vector<float> q(static_cast<size_t>(T) * n_heads * idx_dim, 0.25f);
    std::vector<float> w(static_cast<size_t>(T) * n_heads, 0.75f);
    uint8_t* d_cache = d_alloc_bytes(static_cast<size_t>(cur_len) * nm::dsa_idx_row_bytes(idx_dim));
    float* d_k_all = d_alloc<float>(k_float.size());
    float* d_q = d_alloc<float>(q.size());
    float* d_w = d_alloc<float>(w.size());
    float* d_scores = d_alloc<float>(static_cast<size_t>(dsa::kDsaScoreBatch) * max_ctx);
    uint32_t* d_sel = d_alloc<uint32_t>(dsa::dsa_select_scratch_words());
    int32_t* d_topk = d_alloc<int32_t>(static_cast<size_t>(T) * topk);
    int* d_cnt = d_alloc<int>(T);

    cudaMemcpy(d_k_all, k_float.data(), k_float.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice);
    dsa::dsa_indexer_append_only(d_k_all, d_cache, cur_len, 0, idx_dim, 0);
    std::vector<int32_t> got(static_cast<size_t>(T) * topk), got2(static_cast<size_t>(T) * topk);
    for (int rep = 0; rep < 2; ++rep) {
        dsa::dsa_indexer_append_and_topk(d_q, d_k_all + static_cast<size_t>(pos0) * idx_dim, d_w, d_cache, d_scores,
                                         d_sel, d_topk, d_cnt, T, pos0, max_ctx, n_heads, idx_dim, topk, 0);
        check(cudaGetLastError() == cudaSuccess, "long batch topk launches");
        check(cudaDeviceSynchronize() == cudaSuccess, "long batch topk runs");
        if (rep == 0) {
            cudaMemcpy(got.data(), d_topk, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        } else {
            cudaMemcpy(got2.data(), d_topk, got2.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        }
    }
    bool lowest_order = true;
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < topk; ++i)
            lowest_order = lowest_order && got[static_cast<size_t>(t) * topk + i] == i;
    std::printf("topk long batch cur_len=%d topk=%d T=%d: deterministic=%d lowest-order=%d\n", cur_len, topk, T,
                static_cast<int>(got == got2), static_cast<int>(lowest_order));
    check(got == got2, "long-batch top-k selection is deterministic");
    check(lowest_order, "long-batch top-k selection takes the lowest positions in order");

    cudaFree(d_cache);
    cudaFree(d_k_all);
    cudaFree(d_q);
    cudaFree(d_w);
    cudaFree(d_scores);
    cudaFree(d_sel);
    cudaFree(d_topk);
    cudaFree(d_cnt);
}

void run_attention_case(const char* name, int cur_len, int n_sel, int topk_stride, Lcg& rng, bool bf16_kv,
                        bool wide) {
    const int n_heads = 16;
    const int head_dim = 256;
    const int T = 4;
    const int max_ctx = cur_len;
    const int pos0 = max_ctx - T;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    const dsa::KvFmt fmt = bf16_kv ? dsa::KvFmt::Bf16 : dsa::KvFmt::Fp8;
    const size_t kv_row_bytes = nm::dsa_kv_row_bytes(head_dim, bf16_kv);

    std::vector<float> k_all(static_cast<size_t>(max_ctx) * head_dim);
    std::vector<float> v_all(static_cast<size_t>(max_ctx) * head_dim);
    for (int j = 0; j < max_ctx; ++j)
        for (int g = 0; g < head_dim / 128; ++g) {
            const float mag = wide ? ((j + g) % 2 == 0 ? 1200.0f : 1e-4f) : 1.0f;
            for (int d = 0; d < 128; ++d) {
                const size_t at = static_cast<size_t>(j) * head_dim + g * 128 + d;
                if (wide) {
                    k_all[at] = mag * (0.55f + 0.35f * std::fabs(rng.unit()));
                    v_all[at] = mag * (0.55f + 0.35f * std::fabs(rng.unit()));
                } else {
                    k_all[at] = rng.unit();
                    v_all[at] = rng.unit();
                }
            }
        }
    std::vector<float> k_deq(static_cast<size_t>(max_ctx) * head_dim);
    std::vector<float> v_deq(static_cast<size_t>(max_ctx) * head_dim);
    for (int j = 0; j < max_ctx; ++j) {
        const float* kr = k_all.data() + static_cast<size_t>(j) * head_dim;
        const float* vr = v_all.data() + static_cast<size_t>(j) * head_dim;
        if (bf16_kv) {
            for (int d = 0; d < head_dim; ++d) {
                k_deq[static_cast<size_t>(j) * head_dim + d] = bf16_to_float_cpu(float_to_bf16_cpu(kr[d]));
                v_deq[static_cast<size_t>(j) * head_dim + d] = bf16_to_float_cpu(float_to_bf16_cpu(vr[d]));
            }
        } else {
            std::vector<float> kd, vd;
            cpu_quant_deq_fp8(kr, head_dim, kd);
            cpu_quant_deq_fp8(vr, head_dim, vd);
            std::memcpy(k_deq.data() + static_cast<size_t>(j) * head_dim, kd.data(), kd.size() * sizeof(float));
            std::memcpy(v_deq.data() + static_cast<size_t>(j) * head_dim, vd.data(), vd.size() * sizeof(float));
        }
    }

    std::vector<float> q(static_cast<size_t>(T) * n_heads * head_dim);
    for (auto& v : q) v = rng.unit();
    std::vector<int32_t> topk_idx(static_cast<size_t>(T) * topk_stride, -1);
    std::vector<int> topk_cnt(T, n_sel);
    for (int t = 0; t < T; ++t) {
        const int cur_len_t = pos0 + t + 1;
        std::vector<int> pool(static_cast<size_t>(cur_len_t));
        std::iota(pool.begin(), pool.end(), 0);
        for (int i = 0; i < n_sel; ++i) {
            const int j = i + static_cast<int>(rng.next() % static_cast<unsigned int>(cur_len_t - i));
            std::swap(pool[static_cast<size_t>(i)], pool[static_cast<size_t>(j)]);
            topk_idx[static_cast<size_t>(t) * topk_stride + i] = pool[static_cast<size_t>(i)];
        }
    }

    uint8_t* d_kv = d_alloc_bytes(static_cast<size_t>(max_ctx) * kv_row_bytes);
    float* d_ka = d_alloc<float>(k_all.size());
    float* d_va = d_alloc<float>(v_all.size());
    float* d_q = d_alloc<float>(q.size());
    int32_t* d_idx = d_alloc<int32_t>(topk_idx.size());
    int* d_cnt = d_alloc<int>(T);
    float* d_out = d_alloc<float>(static_cast<size_t>(T) * n_heads * head_dim);
    float* d_ws = d_alloc<float>(dsa::dsa_sparse_mqa_workspace_floats(T, n_heads, topk_stride, head_dim));

    cudaMemcpy(d_ka, k_all.data(), k_all.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_va, v_all.data(), v_all.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_idx, topk_idx.data(), topk_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cnt, topk_cnt.data(), static_cast<size_t>(T) * sizeof(int), cudaMemcpyHostToDevice);
    dsa::dsa_kv_append_only(d_ka, d_va, d_kv, fmt, max_ctx, 0, head_dim, 0);
    check(cudaGetLastError() == cudaSuccess, "kv append-only launches");
    check(cudaDeviceSynchronize() == cudaSuccess, "kv append-only runs");
    std::vector<uint8_t> first_row(kv_row_bytes);
    cudaMemcpy(first_row.data(), d_kv, kv_row_bytes, cudaMemcpyDeviceToHost);
    std::vector<uint8_t> expected_row;
    if (bf16_kv)
        cpu_bf16_kv_row(k_all.data(), v_all.data(), head_dim, expected_row);
    else
        cpu_fp8_kv_row(k_all.data(), v_all.data(), head_dim, expected_row);
    check(first_row == expected_row, bf16_kv ? "BF16 KV row layout matches CPU" : "scaled FP8 KV row layout matches CPU");

    dsa::dsa_sparse_mqa(d_q, d_ka + static_cast<size_t>(pos0) * head_dim,
                        d_va + static_cast<size_t>(pos0) * head_dim, d_kv, fmt, d_idx, d_cnt, d_out, d_ws, T, pos0,
                        max_ctx, n_heads, head_dim, topk_stride, 0);
    check(cudaGetLastError() == cudaSuccess, "sparse MQA launches");
    check(cudaDeviceSynchronize() == cudaSuccess, "sparse MQA runs");
    std::vector<float> gpu(static_cast<size_t>(T) * n_heads * head_dim);
    cudaMemcpy(gpu.data(), d_out, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

    std::vector<float> cpu(gpu.size(), 0.0f);
    std::vector<float> cpu_bf16q(gpu.size(), 0.0f);
    auto round_bf16 = [](float x) -> float {
        uint32_t u = 0;
        std::memcpy(&u, &x, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        float out = 0.0f;
        std::memcpy(&out, &u, 4);
        return out;
    };
    for (int t = 0; t < T; ++t) {
        const int32_t* ids = topk_idx.data() + static_cast<size_t>(t) * topk_stride;
        for (int h = 0; h < n_heads; ++h) {
            const float* qh = q.data() + (static_cast<size_t>(t) * n_heads + h) * head_dim;
            std::vector<double> s(static_cast<size_t>(n_sel)), sb(static_cast<size_t>(n_sel));
            double m = -std::numeric_limits<double>::infinity();
            double mb = -std::numeric_limits<double>::infinity();
            for (int k = 0; k < n_sel; ++k) {
                const float* kr = k_deq.data() + static_cast<size_t>(ids[k]) * head_dim;
                double dot = 0.0, dotb = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(qh[d]) * static_cast<double>(kr[d]);
                    dotb += static_cast<double>(round_bf16(qh[d])) * static_cast<double>(kr[d]);
                }
                s[static_cast<size_t>(k)] = dot * scale;
                sb[static_cast<size_t>(k)] = dotb * scale;
                m = std::max(m, s[static_cast<size_t>(k)]);
                mb = std::max(mb, sb[static_cast<size_t>(k)]);
            }
            std::vector<double> num(head_dim, 0.0), numb(head_dim, 0.0);
            double denom = 0.0, denomb = 0.0;
            for (int k = 0; k < n_sel; ++k) {
                const double w = std::exp(s[static_cast<size_t>(k)] - m);
                const double wb = std::exp(sb[static_cast<size_t>(k)] - mb);
                denom += w;
                denomb += wb;
                const float* vr = v_deq.data() + static_cast<size_t>(ids[k]) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    num[static_cast<size_t>(d)] += w * static_cast<double>(vr[d]);
                    numb[static_cast<size_t>(d)] += static_cast<double>(round_bf16(static_cast<float>(wb))) *
                                                    static_cast<double>(vr[d]);
                }
            }
            const size_t base = (static_cast<size_t>(t) * n_heads + h) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                cpu[base + d] = static_cast<float>(num[static_cast<size_t>(d)] / denom);
                cpu_bf16q[base + d] = static_cast<float>(numb[static_cast<size_t>(d)] / denomb);
            }
        }
    }

    double max_abs = 0.0, max_ref = 0.0, se = 0.0, sr = 0.0;
    double seb = 0.0, srb = 0.0;
    for (size_t i = 0; i < gpu.size(); ++i) {
        const double d = std::fabs(static_cast<double>(gpu[i]) - static_cast<double>(cpu[i]));
        se += d * d;
        sr += static_cast<double>(cpu[i]) * static_cast<double>(cpu[i]);
        max_abs = std::max(max_abs, d);
        max_ref = std::max(max_ref, std::fabs(static_cast<double>(cpu[i])));
        const double db = std::fabs(static_cast<double>(gpu[i]) - static_cast<double>(cpu_bf16q[i]));
        seb += db * db;
        srb += static_cast<double>(cpu_bf16q[i]) * static_cast<double>(cpu_bf16q[i]);
    }
    const double rms_rel = std::sqrt(se / std::max(1e-30, sr));
    const double rms_rel_bf16 = std::sqrt(seb / std::max(1e-30, srb));
    std::printf("attention %-8s cur_len=%-5d sel=%4d T=%d: max_abs %.2e rms_rel %.2e (vs bf16-TC ref %.2e)\n", name,
                cur_len, n_sel, T, max_abs, rms_rel, rms_rel_bf16);
    // BF16 Tensor-Core mma_bf16 rounds Q and softmax weights P' to BF16 (7-bit mantissa): check tight match vs BF16-TC
    // reference and bounded drift vs unrounded FP32-Q reference.
    check(rms_rel_bf16 < 2e-3, "sparse MQA matches BF16-TC CPU double reference (rms_rel < 2e-3)");
    check(rms_rel < 1e-2, "sparse MQA matches FP32-Q CPU double reference (rms_rel < 1e-2)");

    // Each token run alone at its own position must reproduce its row in the batch.
    float* d_out1 = d_alloc<float>(static_cast<size_t>(n_heads) * head_dim);
    float* d_ws1 = d_alloc<float>(dsa::dsa_sparse_mqa_workspace_floats(1, n_heads, topk_stride, head_dim));
    int* d_cnt1 = d_alloc<int>(1);
    double alone_diff = 0.0;
    for (int t = 0; t < T; ++t) {
        const int one = n_sel;
        cudaMemcpy(d_cnt1, &one, sizeof(int), cudaMemcpyHostToDevice);
        dsa::dsa_sparse_mqa(d_q + static_cast<size_t>(t) * n_heads * head_dim,
                            d_ka + static_cast<size_t>(pos0 + t) * head_dim,
                            d_va + static_cast<size_t>(pos0 + t) * head_dim, d_kv, fmt,
                            d_idx + static_cast<size_t>(t) * topk_stride, d_cnt1, d_out1, d_ws1, 1, pos0 + t, max_ctx,
                            n_heads, head_dim, topk_stride, 0);
        if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
            check(false, "single-token sparse MQA runs");
            break;
        }
        std::vector<float> one_out(static_cast<size_t>(n_heads) * head_dim);
        cudaMemcpy(one_out.data(), d_out1, one_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
        const size_t base = static_cast<size_t>(t) * n_heads * head_dim;
        for (size_t i = 0; i < one_out.size(); ++i)
            alone_diff = std::max(alone_diff, std::fabs(static_cast<double>(one_out[i]) - gpu[base + i]));
    }
    std::printf("attention %-8s cur_len=%-5d lone token vs batch row: max_abs %.2e\n", name, cur_len, alone_diff);
    check(alone_diff == 0.0, "sparse MQA output is batch/position independent");
    cudaFree(d_out1);
    cudaFree(d_ws1);
    cudaFree(d_cnt1);

    cudaFree(d_kv);
    cudaFree(d_ka);
    cudaFree(d_va);
    cudaFree(d_q);
    cudaFree(d_idx);
    cudaFree(d_cnt);
    cudaFree(d_out);
    cudaFree(d_ws);
}

void run_dpos_variants_case(Lcg& rng) {
    const int T = 2;
    const int pos0 = 20;
    const int max_ctx = 64;
    const int head_dim = 256;
    const int n_heads = 4;
    const int idx_dim = 128;
    const int topk = 32;
    const int topk_stride = 32;

    std::vector<float> k(static_cast<size_t>(T) * head_dim);
    std::vector<float> v(static_cast<size_t>(T) * head_dim);
    for (auto& x : k) x = rng.unit();
    for (auto& x : v) x = rng.unit();
    std::vector<float> ik(static_cast<size_t>(T) * idx_dim);
    for (auto& x : ik) x = rng.unit();
    std::vector<float> q(static_cast<size_t>(T) * n_heads * head_dim);
    for (auto& x : q) x = rng.unit();

    uint8_t* d_kv = d_alloc_bytes(static_cast<size_t>(max_ctx) * nm::dsa_kv_row_bytes(head_dim, false));
    uint8_t* d_kv_dpos = d_alloc_bytes(static_cast<size_t>(max_ctx) * nm::dsa_kv_row_bytes(head_dim, false));
    uint8_t* d_idx = d_alloc_bytes(static_cast<size_t>(max_ctx) * nm::dsa_idx_row_bytes(idx_dim));
    uint8_t* d_idx_dpos = d_alloc_bytes(static_cast<size_t>(max_ctx) * nm::dsa_idx_row_bytes(idx_dim));
    float* d_k = d_alloc<float>(k.size());
    float* d_v = d_alloc<float>(v.size());
    float* d_ik = d_alloc<float>(ik.size());
    float* d_q = d_alloc<float>(q.size());
    int32_t* d_dpos = d_alloc<int32_t>(1);
    int32_t h_pos = pos0;
    cudaMemcpy(d_dpos, &h_pos, sizeof(h_pos), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k.data(), k.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ik, ik.data(), ik.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_kv, 0, static_cast<size_t>(max_ctx) * nm::dsa_kv_row_bytes(head_dim, false));
    cudaMemset(d_kv_dpos, 0, static_cast<size_t>(max_ctx) * nm::dsa_kv_row_bytes(head_dim, false));
    cudaMemset(d_idx, 0, static_cast<size_t>(max_ctx) * nm::dsa_idx_row_bytes(idx_dim));
    cudaMemset(d_idx_dpos, 0, static_cast<size_t>(max_ctx) * nm::dsa_idx_row_bytes(idx_dim));

    dsa::dsa_kv_append_only(d_k, d_v, d_kv, dsa::KvFmt::Fp8, T, pos0, head_dim, 0);
    int32_t* d_sel = d_alloc<int32_t>(static_cast<size_t>(T) * topk_stride);
    int* d_cnt = d_alloc<int>(T);
    std::vector<int32_t> sel(static_cast<size_t>(T) * topk_stride, 0);
    std::vector<int> cnt(T, 0);
    for (int t = 0; t < T; ++t) {
        const int cur_len = pos0 + t + 1;
        const int n = std::min(topk, cur_len);
        cnt[static_cast<size_t>(t)] = n;
        for (int i = 0; i < n; ++i) sel[static_cast<size_t>(t) * topk_stride + i] = i;
    }
    cudaMemcpy(d_sel, sel.data(), sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cnt, cnt.data(), cnt.size() * sizeof(int), cudaMemcpyHostToDevice);
    float* d_out = d_alloc<float>(static_cast<size_t>(T) * n_heads * head_dim);
    float* d_out_dpos = d_alloc<float>(static_cast<size_t>(T) * n_heads * head_dim);
    dsa::dsa_sparse_mqa(d_q, d_k, d_v, d_kv, dsa::KvFmt::Fp8, d_sel, d_cnt, d_out, nullptr, T, pos0, max_ctx,
                        n_heads, head_dim, topk_stride, 0);
    dsa::dsa_sparse_mqa_dpos(d_q, d_k, d_v, d_kv_dpos, dsa::KvFmt::Fp8, d_sel, d_cnt, d_out_dpos, nullptr, T, d_dpos,
                             n_heads, head_dim, topk_stride, 0);
    check(cudaGetLastError() == cudaSuccess, "dpos sparse MQA launches");
    check(cudaDeviceSynchronize() == cudaSuccess, "dpos sparse MQA runs");
    std::vector<uint8_t> kv_a(static_cast<size_t>(max_ctx) * nm::dsa_kv_row_bytes(head_dim, false));
    std::vector<uint8_t> kv_b(kv_a.size());
    cudaMemcpy(kv_a.data(), d_kv, kv_a.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(kv_b.data(), d_kv_dpos, kv_b.size(), cudaMemcpyDeviceToHost);
    check(kv_a == kv_b, "dpos KV append matches scalar KV append");
    std::vector<float> oa(static_cast<size_t>(T) * n_heads * head_dim);
    std::vector<float> ob(oa.size());
    cudaMemcpy(oa.data(), d_out, oa.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(ob.data(), d_out_dpos, ob.size() * sizeof(float), cudaMemcpyDeviceToHost);
    double max_diff = 0.0;
    for (size_t i = 0; i < oa.size(); ++i)
        max_diff = std::max(max_diff, std::fabs(static_cast<double>(oa[i]) - static_cast<double>(ob[i])));
    std::printf("dpos sparse MQA vs scalar: max_abs %.2e\n", max_diff);
    check(max_diff == 0.0, "dpos sparse MQA matches scalar path");

    // Indexer dpos append/causal fill with large topk so no scoring is needed.
    dsa::dsa_indexer_append_only(d_ik, d_idx, T, pos0, idx_dim, 0);
    int32_t* d_idx_out_dpos = d_alloc<int32_t>(static_cast<size_t>(T) * 2048);
    int* d_icnt_dpos = d_alloc<int>(T);
    dsa::dsa_indexer_append_causal_dpos(d_ik, d_idx_dpos, d_idx_out_dpos, d_icnt_dpos, T, d_dpos, idx_dim, 2048, 0);
    check(cudaGetLastError() == cudaSuccess, "dpos indexer append launches");
    check(cudaDeviceSynchronize() == cudaSuccess, "dpos indexer append runs");
    std::vector<uint8_t> ia(static_cast<size_t>(max_ctx) * nm::dsa_idx_row_bytes(idx_dim));
    std::vector<uint8_t> ib(ia.size());
    cudaMemcpy(ia.data(), d_idx, ia.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(ib.data(), d_idx_dpos, ib.size(), cudaMemcpyDeviceToHost);
    check(ia == ib, "dpos indexer append matches scalar append");
    std::vector<int> icnt_d(T);
    cudaMemcpy(icnt_d.data(), d_icnt_dpos, static_cast<size_t>(T) * sizeof(int), cudaMemcpyDeviceToHost);
    check(icnt_d[0] == pos0 + 1 && icnt_d[1] == pos0 + 2, "dpos causal counts follow d_pos");
    std::vector<int32_t> ci(static_cast<size_t>(T) * 2048);
    cudaMemcpy(ci.data(), d_idx_out_dpos, ci.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    check(ci[0] == 0 && ci[pos0] == pos0 && ci[2048 + 0] == 0 && ci[2048 + pos0 + 1] == pos0 + 1,
          "dpos causal indices are 0..pos+t");

    cudaFree(d_icnt_dpos);
    cudaFree(d_idx_out_dpos);
    cudaFree(d_sel);
    cudaFree(d_cnt);
    cudaFree(d_out);
    cudaFree(d_out_dpos);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_ik);
    cudaFree(d_q);
    cudaFree(d_dpos);
    cudaFree(d_kv);
    cudaFree(d_kv_dpos);
    cudaFree(d_idx);
    cudaFree(d_idx_dpos);
}

// Verify graphed dpos indexer scoring and multi-block top-k selection at full 1M context (bucket 9, past 512K).
void run_dpos_1m_indexer_case() {
    constexpr int max_ctx = 1048576;
    constexpr int T = 4;
    constexpr int pos0 = max_ctx - T;
    constexpr int n_heads = 4;
    constexpr int idx_dim = 128;
    constexpr int topk = 2048;

    const size_t row_b = nm::dsa_idx_row_bytes(idx_dim);
    std::vector<float> zero_row(idx_dim, 0.0f);
    std::vector<float> hot_row(idx_dim, 1.0f);
    std::vector<uint8_t> hot_encoded;
    cpu_idx_row(hot_row.data(), idx_dim, hot_encoded);

    // Plant high-scoring keys across the entire 1M span, including past 512K and right below pos0.
    const std::vector<int> planted = {7, 4099, 262145, 524287, 524288, 700001, 900003, pos0 - 2, pos0 - 1};

    uint8_t* d_idx = d_alloc_bytes(static_cast<size_t>(max_ctx) * row_b);
    cudaMemset(d_idx, 0, static_cast<size_t>(max_ctx) * row_b);
    for (int k : planted) {
        cudaMemcpy(d_idx + static_cast<size_t>(k) * row_b, hot_encoded.data(), row_b, cudaMemcpyHostToDevice);
    }

    std::vector<float> q(static_cast<size_t>(T) * n_heads * idx_dim, 1.0f);
    std::vector<float> w(static_cast<size_t>(T) * n_heads, 1.0f);
    std::vector<float> k_new(static_cast<size_t>(T) * idx_dim, 1.0f);
    float* d_q = d_alloc<float>(q.size());
    float* d_w = d_alloc<float>(w.size());
    float* d_k_new = d_alloc<float>(k_new.size());
    float* d_scores = d_alloc<float>(static_cast<size_t>(dsa::kDsaScoreBatch) * max_ctx);
    uint32_t* d_sel_scr = d_alloc<uint32_t>(dsa::dsa_select_scratch_words(dsa::kDsaScoreBatch, topk, max_ctx));
    int32_t* d_topk = d_alloc<int32_t>(static_cast<size_t>(T) * topk);
    int* d_cnt = d_alloc<int>(T);
    int32_t* d_dpos = d_alloc<int32_t>(1);
    int32_t h_pos = pos0;
    cudaMemcpy(d_dpos, &h_pos, sizeof(h_pos), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k_new, k_new.data(), k_new.size() * sizeof(float), cudaMemcpyHostToDevice);

    dsa::dsa_indexer_append_and_topk_dpos(d_q, d_k_new, d_w, d_idx, d_scores, d_sel_scr, d_topk, d_cnt, T, d_dpos,
                                          max_ctx, max_ctx, n_heads, idx_dim, topk, 0);
    check(cudaGetLastError() == cudaSuccess, "1M dpos indexer launches");
    check(cudaDeviceSynchronize() == cudaSuccess, "1M dpos indexer runs");

    std::vector<int> cnt(T);
    std::vector<int32_t> got(static_cast<size_t>(T) * topk);
    cudaMemcpy(cnt.data(), d_cnt, cnt.size() * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(got.data(), d_topk, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);

    for (int t = 0; t < T; ++t) {
        check(cnt[static_cast<size_t>(t)] == topk, "1M dpos topk count == 2048");
        const int32_t* row = got.data() + static_cast<size_t>(t) * topk;
        bool all_found = true;
        for (int k : planted) {
            if (!std::binary_search(row, row + topk, k)) all_found = false;
        }
        // Each newly appended token at pos0..pos0+t also has a hot key and must be selected.
        for (int j = 0; j <= t; ++j) {
            if (!std::binary_search(row, row + topk, pos0 + j)) all_found = false;
        }
        // Strictly ascending and causally bounded (<= pos0 + t).
        bool ordered = true;
        for (int i = 0; i < topk; ++i) {
            if (row[i] < 0 || row[i] > pos0 + t) ordered = false;
            if (i > 0 && row[i] <= row[i - 1]) ordered = false;
        }
        check(all_found, "1M dpos indexer selects all planted keys past 512K and up to 1M");
        check(ordered, "1M dpos indexer indices strictly ascending and causal");
    }

    cudaFree(d_dpos);
    cudaFree(d_cnt);
    cudaFree(d_topk);
    cudaFree(d_sel_scr);
    cudaFree(d_scores);
    cudaFree(d_k_new);
    cudaFree(d_w);
    cudaFree(d_q);
    cudaFree(d_idx);
}

void run_bf16_indexer_case(int cur_len, int topk, Lcg& rng) {
    const int n_idx_heads = 4;
    const int idx_dim = 128;
    const int T = 4;
    const int max_ctx = cur_len;
    const int pos0 = max_ctx - T;
    const size_t row_bytes = nm::dsa_idx_row_bytes(idx_dim, true);
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_dim * n_idx_heads));

    std::vector<float> k_all(static_cast<size_t>(max_ctx) * idx_dim);
    std::vector<float> q(static_cast<size_t>(T) * n_idx_heads * idx_dim);
    std::vector<float> w(static_cast<size_t>(T) * n_idx_heads);
    for (float& v : k_all) v = rng.unit();
    for (float& v : q) v = rng.unit();
    for (float& v : w) v = 0.5f + 0.5f * std::fabs(rng.unit());

    uint8_t* d_cache = d_alloc_bytes(static_cast<size_t>(max_ctx) * row_bytes);
    float* d_k = d_alloc<float>(k_all.size());
    float* d_q = d_alloc<float>(q.size());
    float* d_w = d_alloc<float>(w.size());
    float* d_scores = d_alloc<float>(static_cast<size_t>(dsa::kDsaScoreBatch) * max_ctx);
    uint32_t* d_sel = d_alloc<uint32_t>(dsa::dsa_select_scratch_words());
    int32_t* d_topk = d_alloc<int32_t>(static_cast<size_t>(T) * topk);
    int* d_cnt = d_alloc<int>(T);
    cudaMemcpy(d_k, k_all.data(), k_all.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice);

    dsa::dsa_indexer_append_only(d_k, d_cache, pos0, 0, idx_dim, nullptr, dsa::IdxFmt::Bf16);
    dsa::dsa_indexer_append_and_topk(d_q, d_k + static_cast<size_t>(pos0) * idx_dim, d_w, d_cache, d_scores, d_sel,
                                     d_topk, d_cnt, T, pos0, max_ctx, n_idx_heads, idx_dim, topk, nullptr,
                                     dsa::IdxFmt::Bf16);
    cudaDeviceSynchronize();

    std::vector<float> gpu_scores(static_cast<size_t>(T) * max_ctx);
    cudaMemcpy(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), cudaMemcpyDeviceToHost);
    double max_abs = 0.0;
    for (int t = 0; t < T; ++t) {
        const int len = pos0 + t + 1;
        for (int j = 0; j < len; ++j) {
            float total = 0.0f;
            for (int h = 0; h < n_idx_heads; ++h) {
                float dot = 0.0f;
                for (int d = 0; d < idx_dim; ++d) {
                    const float qv = bf16_to_float_cpu(float_to_bf16_cpu(q[(static_cast<size_t>(t) * n_idx_heads + h) * idx_dim + d]));
                    const float kv = bf16_to_float_cpu(float_to_bf16_cpu(k_all[static_cast<size_t>(j) * idx_dim + d]));
                    dot = std::fma(qv, kv, dot);
                }
                total = std::fma(w[static_cast<size_t>(t) * n_idx_heads + h] * w_scale, std::max(0.0f, dot), total);
            }
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(gpu_scores[static_cast<size_t>(t) * max_ctx + j]) - total));
        }
    }
    std::printf("bf16 indexer cur_len=%d topk=%d: max_abs=%.6g\n", cur_len, topk, max_abs);
    check(max_abs <= 1e-4, "bf16 indexer scores match CPU reference");

    cudaFree(d_cache); cudaFree(d_k); cudaFree(d_q); cudaFree(d_w);
    cudaFree(d_scores); cudaFree(d_sel); cudaFree(d_topk); cudaFree(d_cnt);
}

void run_segs_batch_case(Lcg& rng) {
    // Multi-segment batched DSA decode parity (4 mixed segments: 2 causal <= topk, 2 > topk) vs single-segment path.
    const int n_segs = 4;
    const int seg_T[n_segs] = {1, 3, 2, 1};
    const int seg_pos[n_segs] = {120, 410, 2100, 2200};
    const int n_heads = 16, head_dim = 256, n_idx_heads = 4, idx_dim = 128, topk = 512, max_ctx = 2560;
    int h_row0[n_segs + 1] = {};
    for (int s = 0; s < n_segs; ++s) h_row0[s + 1] = h_row0[s] + seg_T[s];
    const int R = h_row0[n_segs];

    for (bool bf16 : {false, true}) {
        const auto kv_fmt = bf16 ? dsa::KvFmt::Bf16 : dsa::KvFmt::Fp8;
        const auto idx_fmt = bf16 ? dsa::IdxFmt::Bf16 : dsa::IdxFmt::Fp8;
        const size_t kv_rb = nm::dsa_kv_row_bytes(head_dim, bf16);
        const size_t idx_rb = nm::dsa_idx_row_bytes(idx_dim, bf16);

        uint8_t* d_kv_ref[n_segs] = {};
        uint8_t* d_kv_seg[n_segs] = {};
        uint8_t* d_idx_ref[n_segs] = {};
        uint8_t* d_idx_seg[n_segs] = {};
        for (int s = 0; s < n_segs; ++s) {
            d_kv_ref[s] = d_alloc_bytes(static_cast<size_t>(max_ctx) * kv_rb);
            d_kv_seg[s] = d_alloc_bytes(static_cast<size_t>(max_ctx) * kv_rb);
            d_idx_ref[s] = d_alloc_bytes(static_cast<size_t>(max_ctx) * idx_rb);
            d_idx_seg[s] = d_alloc_bytes(static_cast<size_t>(max_ctx) * idx_rb);
            // Pre-fill prefix [0, seg_pos[s]) with identical random history in ref and seg caches.
            std::vector<float> hk(static_cast<size_t>(seg_pos[s]) * head_dim);
            std::vector<float> hv(static_cast<size_t>(seg_pos[s]) * head_dim);
            std::vector<float> hik(static_cast<size_t>(seg_pos[s]) * idx_dim);
            for (float& x : hk) x = rng.unit();
            for (float& x : hv) x = rng.unit();
            for (float& x : hik) x = rng.unit();
            float* dk = d_alloc<float>(hk.size());
            float* dv = d_alloc<float>(hv.size());
            float* dik = d_alloc<float>(hik.size());
            cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dv, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dik, hik.data(), hik.size() * 4, cudaMemcpyHostToDevice);
            dsa::dsa_kv_append_only(dk, dv, d_kv_ref[s], kv_fmt, seg_pos[s], 0, head_dim, 0);
            dsa::dsa_indexer_append_only(dik, d_idx_ref[s], seg_pos[s], 0, idx_dim, 0, idx_fmt);
            cudaMemcpy(d_kv_seg[s], d_kv_ref[s], static_cast<size_t>(seg_pos[s]) * kv_rb, cudaMemcpyDeviceToDevice);
            cudaMemcpy(d_idx_seg[s], d_idx_ref[s], static_cast<size_t>(seg_pos[s]) * idx_rb, cudaMemcpyDeviceToDevice);
            cudaFree(dk); cudaFree(dv); cudaFree(dik);
        }

        std::vector<float> q(static_cast<size_t>(R) * n_heads * head_dim);
        std::vector<float> k(static_cast<size_t>(R) * head_dim), v(static_cast<size_t>(R) * head_dim);
        std::vector<float> iq(static_cast<size_t>(R) * n_idx_heads * idx_dim);
        std::vector<float> ik(static_cast<size_t>(R) * idx_dim), iw(static_cast<size_t>(R) * n_idx_heads);
        for (float& x : q) x = rng.unit();
        for (float& x : k) x = rng.unit();
        for (float& x : v) x = rng.unit();
        for (float& x : iq) x = rng.unit();
        for (float& x : ik) x = rng.unit();
        for (float& x : iw) x = rng.unit();

        float *dq = d_alloc<float>(q.size()), *dk = d_alloc<float>(k.size()), *dv = d_alloc<float>(v.size());
        float *diq = d_alloc<float>(iq.size()), *dik = d_alloc<float>(ik.size()), *diw = d_alloc<float>(iw.size());
        float *dout_ref = d_alloc<float>(q.size()), *dout_seg = d_alloc<float>(q.size());
        float* d_scores = d_alloc<float>(static_cast<size_t>(dsa::kDsaScoreBatch) * max_ctx);
        uint32_t* d_sel = d_alloc<uint32_t>(dsa::dsa_select_scratch_words(dsa::kDsaScoreBatch, topk, max_ctx));
        float* d_mqa = d_alloc<float>(dsa::dsa_sparse_mqa_workspace_floats(dsa::kDsaSparseMqaSplitMaxT, n_heads, topk, head_dim));
        int32_t* d_topk = d_alloc<int32_t>(static_cast<size_t>(R) * topk);
        int* d_cnt = d_alloc<int>(R);
        int32_t* d_row0 = d_alloc<int32_t>(n_segs + 1);
        int32_t* d_pos = d_alloc<int32_t>(n_segs);
        uint8_t** d_idx_ptrs = d_alloc<uint8_t*>(n_segs);
        uint8_t** d_kv_ptrs = d_alloc<uint8_t*>(n_segs);

        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(diq, iq.data(), iq.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dik, ik.data(), ik.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(diw, iw.data(), iw.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_row0, h_row0, sizeof(h_row0), cudaMemcpyHostToDevice);
        cudaMemcpy(d_pos, seg_pos, sizeof(seg_pos), cudaMemcpyHostToDevice);
        cudaMemcpy(d_idx_ptrs, d_idx_seg, sizeof(d_idx_seg), cudaMemcpyHostToDevice);
        cudaMemcpy(d_kv_ptrs, d_kv_seg, sizeof(d_kv_seg), cudaMemcpyHostToDevice);

        // Reference: per-segment calls
        for (int s = 0; s < n_segs; ++s) {
            const int r0 = h_row0[s], T = seg_T[s];
            dsa::dsa_indexer_append_and_topk(
                diq + static_cast<size_t>(r0) * n_idx_heads * idx_dim,
                dik + static_cast<size_t>(r0) * idx_dim,
                diw + static_cast<size_t>(r0) * n_idx_heads,
                d_idx_ref[s], d_scores, d_sel, d_topk, d_cnt, T, seg_pos[s], max_ctx,
                n_idx_heads, idx_dim, topk, 0, idx_fmt);
            dsa::dsa_sparse_mqa(
                dq + static_cast<size_t>(r0) * n_heads * head_dim,
                dk + static_cast<size_t>(r0) * head_dim,
                dv + static_cast<size_t>(r0) * head_dim,
                d_kv_ref[s], kv_fmt, d_topk, d_cnt,
                dout_ref + static_cast<size_t>(r0) * n_heads * head_dim,
                d_mqa, T, seg_pos[s], max_ctx, n_heads, head_dim, topk, 0);
        }

        // Batched multi-segment calls
        dsa::DsaSegTable idx_tab{n_segs, d_row0, d_pos, d_idx_ptrs};
        dsa::dsa_indexer_append_causal_segs(dik, idx_tab, R, d_topk, d_cnt, idx_dim, topk, 0, idx_fmt);
        for (int s = 0; s < n_segs; ++s) {
            if (seg_pos[s] + seg_T[s] <= topk) continue;
            const int r0 = h_row0[s], T = seg_T[s];
            dsa::dsa_indexer_topk_only_dpos_ptrs(
                diq + static_cast<size_t>(r0) * n_idx_heads * idx_dim,
                diw + static_cast<size_t>(r0) * n_idx_heads,
                d_idx_ptrs + s, d_scores, d_sel, d_topk + static_cast<size_t>(r0) * topk, T, d_pos + s,
                seg_pos[s] + T, max_ctx, n_idx_heads, idx_dim, topk, 0, idx_fmt);
        }
        dsa::DsaSegTable kv_tab{n_segs, d_row0, d_pos, d_kv_ptrs};
        dsa::dsa_sparse_mqa_segs(dq, dk, dv, kv_tab, R, kv_fmt, d_topk, d_cnt, dout_seg, d_mqa, n_heads, head_dim,
                                 topk, 0);
        check(cudaDeviceSynchronize() == cudaSuccess, "batched multi-seg DSA runs");

        std::vector<float> oref(q.size()), oseg(q.size());
        cudaMemcpy(oref.data(), dout_ref, q.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(oseg.data(), dout_seg, q.size() * 4, cudaMemcpyDeviceToHost);
        float max_diff = 0.0f;
        for (size_t i = 0; i < oref.size(); ++i) max_diff = std::max(max_diff, std::fabs(oref[i] - oseg[i]));
        std::printf("multi-seg batched DSA (%s, n=4, R=%d): max_diff=%.3g\n", bf16 ? "BF16" : "FP8", R, max_diff);
        check(max_diff == 0.0f, "multi-seg batched DSA matches single-seg bit-for-bit");

        for (int s = 0; s < n_segs; ++s) {
            cudaFree(d_kv_ref[s]); cudaFree(d_kv_seg[s]);
            cudaFree(d_idx_ref[s]); cudaFree(d_idx_seg[s]);
        }
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(diq); cudaFree(dik); cudaFree(diw);
        cudaFree(dout_ref); cudaFree(dout_seg); cudaFree(d_scores); cudaFree(d_sel); cudaFree(d_mqa);
        cudaFree(d_topk); cudaFree(d_cnt); cudaFree(d_row0); cudaFree(d_pos);
        cudaFree(d_idx_ptrs); cudaFree(d_kv_ptrs);
    }
}

}  // namespace

int main() {
    int n_gpus = 0;
    if (cudaGetDeviceCount(&n_gpus) != cudaSuccess || n_gpus <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    bool have = false;
    for (int d = 0; d < n_gpus; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        if (prop.major == 12 && cudaSetDevice(d) == cudaSuccess) {
            have = true;
            break;
        }
    }
    if (!have) {
        std::printf("SKIP: no sm_120 device\n");
        return 77;
    }

    Lcg rng;
    run_indexer_case(512, 256, rng);
    run_indexer_case(2048, 512, rng);
    run_indexer_case(4096, 2048, rng);
    run_indexer_case(32768, 2048, rng);
    run_indexer_case(16384, 256, rng);
    run_indexer_wide_case(rng);
    run_topk_tie_case(300, 128);
    run_topk_tie_case(17000, 256);
    run_topk_long_batch_case(16384, 256, 16);
    run_topk_long_batch_case(40000, 256, 16);
    run_topk_long_batch_case(24576, 2048, 64);
    run_topk_long_batch_case(24576, 2048, 73);
    // Exercises the 4-panel fused sampled-cutoff FP8 indexer at T=64 & T=131 (non-multiple of 64), including
    // negative weights (sign-magnitude flip) and verifying bit-exact index identity against T=1 solo calls.
    {
        for (int neg = 0; neg < 2; ++neg) {
            const int cur_len = 20480;
            const int topk = 2048;
            const int T = neg ? 131 : 64;
            const int n_heads = 4;
            const int idx_dim = 128;
            const int pos0 = cur_len - T;
            std::vector<float> k_all(static_cast<size_t>(cur_len) * idx_dim);
            std::vector<float> q(static_cast<size_t>(T) * n_heads * idx_dim);
            std::vector<float> w(static_cast<size_t>(T) * n_heads);
            for (float& v : k_all) v = rng.unit();
            for (float& v : q) v = rng.unit();
            for (float& v : w) v = neg ? (-0.2f - 0.8f * std::fabs(rng.unit())) : rng.unit();

            uint8_t* d_cache = d_alloc_bytes(static_cast<size_t>(cur_len) * nm::dsa_idx_row_bytes(idx_dim));
            float* d_k = d_alloc<float>(k_all.size());
            float* d_q = d_alloc<float>(q.size());
            float* d_w = d_alloc<float>(w.size());
            float* d_scores = d_alloc<float>(static_cast<size_t>(dsa::kDsaScoreBatch) * cur_len);
            uint32_t* d_sel = d_alloc<uint32_t>(dsa::dsa_select_scratch_words());
            int32_t* d_topk_bat = d_alloc<int32_t>(static_cast<size_t>(T) * topk);
            int32_t* d_topk_solo = d_alloc<int32_t>(static_cast<size_t>(T) * topk);
            int* d_cnt = d_alloc<int>(T);

            cudaMemcpy(d_k, k_all.data(), k_all.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice);
            dsa::dsa_indexer_append_only(d_k, d_cache, cur_len, 0, idx_dim, 0);

            dsa::dsa_indexer_append_and_topk(d_q, d_k + static_cast<size_t>(pos0) * idx_dim, d_w, d_cache, d_scores,
                                             d_sel, d_topk_bat, d_cnt, T, pos0, cur_len, n_heads, idx_dim, topk, 0);
            check(cudaDeviceSynchronize() == cudaSuccess, "fused 4-panel indexer runs");

            for (int t = 0; t < T; ++t) {
                dsa::dsa_indexer_append_and_topk(
                    d_q + static_cast<size_t>(t) * n_heads * idx_dim,
                    d_k + static_cast<size_t>(pos0 + t) * idx_dim,
                    d_w + static_cast<size_t>(t) * n_heads,
                    d_cache, d_scores, d_sel, d_topk_solo + static_cast<size_t>(t) * topk, d_cnt,
                    1, pos0 + t, cur_len, n_heads, idx_dim, topk, 0);
            }
            check(cudaDeviceSynchronize() == cudaSuccess, "solo reference indexer runs");

            std::vector<int32_t> bat(static_cast<size_t>(T) * topk), solo(static_cast<size_t>(T) * topk);
            cudaMemcpy(bat.data(), d_topk_bat, bat.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(solo.data(), d_topk_solo, solo.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
            int mismatches = 0;
            for (size_t i = 0; i < bat.size(); ++i) {
                if (bat[i] != solo[i]) ++mismatches;
            }
            std::printf("fused 4-panel indexer cur_len=%d T=%d neg=%d: mismatches=%d\n", cur_len, T, neg, mismatches);
            check(mismatches == 0, "fused 4-panel indexer matches solo T=1 bit-for-bit");

            cudaFree(d_cache); cudaFree(d_k); cudaFree(d_q); cudaFree(d_w);
            cudaFree(d_scores); cudaFree(d_sel); cudaFree(d_topk_bat); cudaFree(d_topk_solo); cudaFree(d_cnt);
        }
        // Multi-turn small-delta (pos0=10959, T=30) and 800K extreme long-context (cur_len=800000, T=64) regression
        // checks: verifies fused 4-panel indexer cutoff scaling does not overflow cand_cap or corrupt indices at 800K.
        struct LongFusedCase {
            int cur_len;
            int T;
            int check_rows;
        };
        const LongFusedCase long_cases[] = {
            {10989, 30, 30},
            {800000, 64, 8},
        };
        Lcg long_rng;
        for (const auto& lc : long_cases) {
            const int cur_len = lc.cur_len;
            const int topk = 2048;
            const int T = lc.T;
            const int n_heads = 4;
            const int idx_dim = 128;
            const int pos0 = cur_len - T;
            const size_t row_b = nm::dsa_idx_row_bytes(idx_dim);
            // Fill cache by repeating a 4096-row random K tile so 800K setup stays <50 ms while keeping diverse keys.
            constexpr int kTile = 4096;
            std::vector<float> k_tile(static_cast<size_t>(kTile) * idx_dim);
            for (float& v : k_tile) v = long_rng.unit();
            std::vector<float> q(static_cast<size_t>(T) * n_heads * idx_dim);
            std::vector<float> w(static_cast<size_t>(T) * n_heads);
            for (float& v : q) v = long_rng.unit();
            for (float& v : w) v = long_rng.unit();

            uint8_t* d_cache = d_alloc_bytes(static_cast<size_t>(cur_len) * row_b);
            float* d_k_tile = d_alloc<float>(k_tile.size());
            float* d_q = d_alloc<float>(q.size());
            float* d_w = d_alloc<float>(w.size());
            float* d_scores = d_alloc<float>(static_cast<size_t>(dsa::kDsaScoreBatch) * cur_len);
            uint32_t* d_sel = d_alloc<uint32_t>(dsa::dsa_select_scratch_words(dsa::kDsaScoreBatch, topk, cur_len));
            int32_t* d_topk_bat = d_alloc<int32_t>(static_cast<size_t>(T) * topk);
            int32_t* d_topk_solo = d_alloc<int32_t>(static_cast<size_t>(lc.check_rows) * topk);
            int* d_cnt = d_alloc<int>(T);

            cudaMemcpy(d_k_tile, k_tile.data(), k_tile.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice);
            for (int p = 0; p < cur_len; p += kTile) {
                const int n = std::min(kTile, cur_len - p);
                dsa::dsa_indexer_append_only(d_k_tile, d_cache, n, p, idx_dim, 0);
            }
            dsa::dsa_indexer_append_and_topk(d_q, d_k_tile, d_w, d_cache, d_scores, d_sel, d_topk_bat, d_cnt, T, pos0,
                                             cur_len, n_heads, idx_dim, topk, 0);
            check(cudaDeviceSynchronize() == cudaSuccess, "long fused 4-panel indexer runs");

            for (int t = 0; t < lc.check_rows; ++t) {
                dsa::dsa_indexer_append_and_topk(
                    d_q + static_cast<size_t>(t) * n_heads * idx_dim,
                    d_k_tile + static_cast<size_t>(t) * idx_dim,
                    d_w + static_cast<size_t>(t) * n_heads,
                    d_cache, d_scores, d_sel, d_topk_solo + static_cast<size_t>(t) * topk, d_cnt,
                    1, pos0 + t, cur_len, n_heads, idx_dim, topk, 0);
            }
            check(cudaDeviceSynchronize() == cudaSuccess, "long solo reference indexer runs");

            std::vector<int32_t> bat(static_cast<size_t>(lc.check_rows) * topk);
            std::vector<int32_t> solo(static_cast<size_t>(lc.check_rows) * topk);
            cudaMemcpy(bat.data(), d_topk_bat, bat.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(solo.data(), d_topk_solo, solo.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
            int mismatches = 0;
            for (size_t i = 0; i < bat.size(); ++i) {
                if (bat[i] != solo[i]) ++mismatches;
            }
            std::printf("fused 4-panel indexer cur_len=%d T=%d checked=%d: mismatches=%d\n", cur_len, T, lc.check_rows,
                        mismatches);
            check(mismatches == 0, "long fused 4-panel indexer matches solo T=1 bit-for-bit");

            cudaFree(d_cache); cudaFree(d_k_tile); cudaFree(d_q); cudaFree(d_w);
            cudaFree(d_scores); cudaFree(d_sel); cudaFree(d_topk_bat); cudaFree(d_topk_solo); cudaFree(d_cnt);
        }
    }

    run_attention_case("sel300", 512, 300, 512, rng, false, false);
    run_attention_case("sel512", 2048, 512, 2048, rng, false, false);
    run_attention_case("sel1024", 4096, 1024, 2048, rng, false, false);
    run_attention_case("sel2048", 32768, 2048, 2048, rng, false, false);
    run_attention_case("sel333", 4096, 333, 2048, rng, false, false);
    run_attention_case("widefp8", 512, 300, 512, rng, false, true);
    run_attention_case("fp8ns", 256, 200, 200, rng, false, false);
    run_attention_case("bf16s", 512, 300, 512, rng, true, true);
    run_attention_case("bf16ns", 256, 200, 200, rng, true, true);
    run_dpos_variants_case(rng);
    run_dpos_1m_indexer_case();
    run_bf16_indexer_case(512, 256, rng);
    run_segs_batch_case(rng);

    // Host-KV VRAM staging parity: bit-exact match vs direct UVA reads for both fitting and overflow caps,
    // FP8 and BF16 formats, single-session prefill and multi-segment batched decode, plus async dsa_zero_bytes.
    {
        for (bool bf16 : {false, true}) {
            const int n_heads = 16;
            const int head_dim = 256;
            const int cur_len = 512;
            const int T = 24;       // crosses kDsaSparseMqaSplitMaxT=16 to verify multi-slice per-slice staging
            const int T_segs = 8;
            const int topk = 128;
            const int pos0 = cur_len - T;
            const size_t row_b = nm::dsa_kv_row_bytes(head_dim, bf16);
            const auto fmt = bf16 ? dsa::KvFmt::Bf16 : dsa::KvFmt::Fp8;

            std::vector<float> k_all(static_cast<size_t>(cur_len) * head_dim);
            std::vector<float> v_all(static_cast<size_t>(cur_len) * head_dim);
            std::vector<float> q(static_cast<size_t>(T) * n_heads * head_dim);
            for (float& x : k_all) x = rng.unit();
            for (float& x : v_all) x = rng.unit();
            for (float& x : q) x = rng.unit();

            std::vector<int32_t> topk_idx(static_cast<size_t>(T) * topk);
            std::vector<int> topk_cnt(T, topk);
            for (int r = 0; r < T; ++r) {
                for (int j = 0; j < topk; ++j) {
                    // Mix shared keys (0..63) and row-specific keys so both dedup and overflow paths trigger.
                    topk_idx[static_cast<size_t>(r) * topk + j] = (j < 64) ? j : ((64 + r * 37 + j) % cur_len);
                }
            }

            uint8_t* h_uva_kv = nullptr;
            check(cudaHostAlloc(&h_uva_kv, static_cast<size_t>(cur_len) * row_b, cudaHostAllocMapped) == cudaSuccess,
                  "host_kv_stage alloc pinned UVA");
            float* d_k = d_alloc<float>(k_all.size());
            float* d_v = d_alloc<float>(v_all.size());
            float* d_q = d_alloc<float>(q.size());
            int32_t* d_topk = d_alloc<int32_t>(topk_idx.size());
            int* d_cnt = d_alloc<int>(T);
            float* d_out_ref = d_alloc<float>(q.size());
            float* d_out_fit = d_alloc<float>(q.size());
            float* d_out_ovf = d_alloc<float>(q.size());
            float* d_scr = d_alloc<float>(dsa::dsa_sparse_mqa_workspace_floats(T, n_heads, topk, head_dim));
            cudaMemcpy(d_k, k_all.data(), k_all.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_v, v_all.data(), v_all.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_topk, topk_idx.data(), topk_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_cnt, topk_cnt.data(), topk_cnt.size() * sizeof(int), cudaMemcpyHostToDevice);

            dsa::dsa_kv_append_only(d_k, d_v, h_uva_kv, fmt, cur_len, 0, head_dim, 0);
            dsa::dsa_sparse_mqa(d_q, d_k + static_cast<size_t>(pos0) * head_dim,
                                d_v + static_cast<size_t>(pos0) * head_dim, h_uva_kv, fmt, d_topk, d_cnt, d_out_ref,
                                d_scr, T, pos0, cur_len, n_heads, head_dim, topk, 0, 0.0f, nullptr);

            // Stage fitting all unique keys (cap = 512) and tight stage forcing overflow fallback (cap = 48).
            dsa::DsaHostKvStage st{};
            st.cap = 512;
            st.max_ctx = cur_len;
            st.max_rows = dsa::kDsaSparseMqaSplitMaxT;
            st.kv = d_alloc_bytes(static_cast<size_t>(st.cap) * row_b);
            st.stamp = d_alloc<uint32_t>(static_cast<size_t>(cur_len));
            st.remap = d_alloc<int32_t>(static_cast<size_t>(cur_len));
            st.keys = d_alloc<int32_t>(static_cast<size_t>(st.cap));
            st.key_seg = d_alloc<int32_t>(static_cast<size_t>(st.cap));
            st.meta = d_alloc<uint32_t>(2);
            st.topk_out = d_alloc<int32_t>(static_cast<size_t>(st.max_rows) * topk);
            cudaMemset(st.stamp, 0, static_cast<size_t>(cur_len) * sizeof(uint32_t));
            cudaMemset(st.meta, 0, 2 * sizeof(uint32_t));

            dsa::dsa_sparse_mqa(d_q, d_k + static_cast<size_t>(pos0) * head_dim,
                                d_v + static_cast<size_t>(pos0) * head_dim, h_uva_kv, fmt, d_topk, d_cnt, d_out_fit,
                                d_scr, T, pos0, cur_len, n_heads, head_dim, topk, 0, 0.0f, &st);
            st.cap = 48;
            dsa::dsa_sparse_mqa(d_q, d_k + static_cast<size_t>(pos0) * head_dim,
                                d_v + static_cast<size_t>(pos0) * head_dim, h_uva_kv, fmt, d_topk, d_cnt, d_out_ovf,
                                d_scr, T, pos0, cur_len, n_heads, head_dim, topk, 0, 0.0f, &st);
            check(cudaDeviceSynchronize() == cudaSuccess, "host_kv_stage single runs");

            std::vector<float> ref(q.size()), fit(q.size()), ovf(q.size());
            cudaMemcpy(ref.data(), d_out_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(fit.data(), d_out_fit, fit.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ovf.data(), d_out_ovf, ovf.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const bool fit_eq = std::memcmp(ref.data(), fit.data(), ref.size() * sizeof(float)) == 0;
            const bool ovf_eq = std::memcmp(ref.data(), ovf.data(), ref.size() * sizeof(float)) == 0;
            std::printf("host_kv_stage single %s: fit_exact=%d overflow_exact=%d\n", bf16 ? "bf16" : "fp8",
                        static_cast<int>(fit_eq), static_cast<int>(ovf_eq));
            check(fit_eq, "host_kv_stage single fitting cap is bit-exact");
            check(ovf_eq, "host_kv_stage single overflow fallback is bit-exact");

            // Multi-segment batched decode with mixed host/VRAM segments (host_seg_mask = 0b101).
            uint8_t* d_vram_kv = d_alloc_bytes(static_cast<size_t>(cur_len) * row_b);
            uint8_t* h_uva_kv2 = nullptr;
            check(cudaHostAlloc(&h_uva_kv2, static_cast<size_t>(cur_len) * row_b, cudaHostAllocMapped) == cudaSuccess,
                  "host_kv_stage alloc second pinned UVA");
            cudaMemcpy(d_vram_kv, h_uva_kv, static_cast<size_t>(cur_len) * row_b, cudaMemcpyHostToDevice);
            std::memcpy(h_uva_kv2, h_uva_kv, static_cast<size_t>(cur_len) * row_b);
            int32_t h_row0[4] = {0, 3, 5, 8};
            int32_t h_pos[3] = {pos0, pos0, pos0};
            uint8_t* h_caches[3] = {h_uva_kv, d_vram_kv, h_uva_kv2};
            int32_t* d_row0 = d_alloc<int32_t>(4);
            int32_t* d_pos = d_alloc<int32_t>(3);
            uint8_t** d_caches = d_alloc<uint8_t*>(3);
            cudaMemcpy(d_row0, h_row0, sizeof(h_row0), cudaMemcpyHostToDevice);
            cudaMemcpy(d_pos, h_pos, sizeof(h_pos), cudaMemcpyHostToDevice);
            cudaMemcpy(d_caches, h_caches, sizeof(h_caches), cudaMemcpyHostToDevice);
            dsa::DsaSegTable segs{.n = 3, .row0 = d_row0, .pos = d_pos, .caches = d_caches};

            dsa::dsa_sparse_mqa_segs(d_q, d_k + static_cast<size_t>(pos0) * head_dim,
                                     d_v + static_cast<size_t>(pos0) * head_dim, segs, T_segs, fmt, d_topk, d_cnt,
                                     d_out_ref, d_scr, n_heads, head_dim, topk, 0, 0.0f, nullptr, 0u);
            st.cap = 512;
            dsa::dsa_sparse_mqa_segs(d_q, d_k + static_cast<size_t>(pos0) * head_dim,
                                     d_v + static_cast<size_t>(pos0) * head_dim, segs, T_segs, fmt, d_topk, d_cnt,
                                     d_out_fit, d_scr, n_heads, head_dim, topk, 0, 0.0f, &st, 0b101u);
            st.cap = 64;
            dsa::dsa_sparse_mqa_segs(d_q, d_k + static_cast<size_t>(pos0) * head_dim,
                                     d_v + static_cast<size_t>(pos0) * head_dim, segs, T_segs, fmt, d_topk, d_cnt,
                                     d_out_ovf, d_scr, n_heads, head_dim, topk, 0, 0.0f, &st, 0b101u);
            check(cudaDeviceSynchronize() == cudaSuccess, "host_kv_stage segs runs");
            const size_t seg_elems = static_cast<size_t>(T_segs) * n_heads * head_dim;
            cudaMemcpy(ref.data(), d_out_ref, seg_elems * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(fit.data(), d_out_fit, seg_elems * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ovf.data(), d_out_ovf, seg_elems * sizeof(float), cudaMemcpyDeviceToHost);
            const bool seg_fit_eq = std::memcmp(ref.data(), fit.data(), seg_elems * sizeof(float)) == 0;
            const bool seg_ovf_eq = std::memcmp(ref.data(), ovf.data(), seg_elems * sizeof(float)) == 0;
            std::printf("host_kv_stage segs   %s: fit_exact=%d overflow_exact=%d\n", bf16 ? "bf16" : "fp8",
                        static_cast<int>(seg_fit_eq), static_cast<int>(seg_ovf_eq));
            check(seg_fit_eq, "host_kv_stage segs fitting cap is bit-exact");
            check(seg_ovf_eq, "host_kv_stage segs overflow fallback is bit-exact");

            // Async dsa_zero_bytes on pinned host memory.
            std::memset(h_uva_kv2, 0xA5, 4096);
            dsa::dsa_zero_bytes(h_uva_kv2 + 16, 2000, 0);
            check(cudaDeviceSynchronize() == cudaSuccess, "dsa_zero_bytes runs");
            bool zero_ok = (h_uva_kv2[15] == 0xA5 && h_uva_kv2[2016] == 0xA5);
            for (int b = 16; b < 2016 && zero_ok; ++b) zero_ok = (h_uva_kv2[b] == 0);
            check(zero_ok, "dsa_zero_bytes zeroes exact pinned UVA range");

            cudaFreeHost(h_uva_kv);
            cudaFreeHost(h_uva_kv2);
            cudaFree(d_vram_kv);
            cudaFree(d_row0);
            cudaFree(d_pos);
            cudaFree(d_caches);
            cudaFree(d_k);
            cudaFree(d_v);
            cudaFree(d_q);
            cudaFree(d_topk);
            cudaFree(d_cnt);
            cudaFree(d_out_ref);
            cudaFree(d_out_fit);
            cudaFree(d_out_ovf);
            cudaFree(d_scr);
            cudaFree(st.kv);
            cudaFree(st.stamp);
            cudaFree(st.remap);
            cudaFree(st.keys);
            cudaFree(st.key_seg);
            cudaFree(st.meta);
            cudaFree(st.topk_out);
        }
    }

    if (g_failures != 0) {
        std::printf("DSA KERNELS PARITY: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("DSA KERNELS PARITY: ok\n");
    return 0;
}
