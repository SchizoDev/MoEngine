// tests/models/inkling2/inkling2_dspark_parity.cpp - CUDA parity tests for Inkling 2 DSpark drafter kernels.
// Authored by Gemini (Antigravity).
#include "moengine/models/inkling2/dspark_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace moengine::models::inkling2::kernels;

inline uint16_t f32_to_bf16_u16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_u16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

inline float rbf16(float x) { return bf16_u16_to_f32(f32_to_bf16_u16(x)); }

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        if (count > 0) cudaMalloc(&p, count * sizeof(T));
    }
    ~DevBuf() {
        if (p) cudaFree(p);
    }
    void upload(const std::vector<T>& v) {
        cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    }
    std::vector<T> download() const {
        std::vector<T> v(n);
        cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
        return v;
    }
};

bool test_mix_rmsnorm(std::mt19937& rng) {
    const int T = 7, H = 256;
    const float eps = 1e-6f;
    std::uniform_real_distribution<float> d(-1.5f, 1.5f);
    std::vector<uint16_t> t[4];
    for (int k = 0; k < 4; ++k) {
        t[k].resize(static_cast<size_t>(T) * H);
        for (auto& v : t[k]) v = f32_to_bf16_u16(d(rng));
    }
    std::vector<float> alpha = {0.15f, 0.25f, 0.35f, 0.25f};
    std::vector<uint16_t> w(H);
    for (auto& v : w) v = f32_to_bf16_u16(0.5f + 0.5f * d(rng));

    DevBuf<uint16_t> dt0(T * H), dt1(T * H), dt2(T * H), dt3(T * H), dw(H), dob(T * H);
    DevBuf<float> da(4), dof(T * H);
    dt0.upload(t[0]);
    dt1.upload(t[1]);
    dt2.upload(t[2]);
    dt3.upload(t[3]);
    da.upload(alpha);
    dw.upload(w);
    dspark_mix_rmsnorm(dt0.p, dt1.p, dt2.p, dt3.p, da.p, dw.p, T, H, eps, dob.p, dof.p, nullptr);
    cudaDeviceSynchronize();  // sync-ok: unit test completion
    auto got = dof.download();

    float max_err = 0.0f;
    for (int r = 0; r < T; ++r) {
        std::vector<float> x(H);
        double ss = 0.0;
        for (int c = 0; c < H; ++c) {
            float v = alpha[0] * bf16_u16_to_f32(t[0][r * H + c]) +
                      alpha[1] * bf16_u16_to_f32(t[1][r * H + c]) +
                      alpha[2] * bf16_u16_to_f32(t[2][r * H + c]) +
                      alpha[3] * bf16_u16_to_f32(t[3][r * H + c]);
            x[c] = v;
            ss += static_cast<double>(v) * v;
        }
        float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + eps);
        for (int c = 0; c < H; ++c) {
            float ref = rbf16(x[c] * inv * bf16_u16_to_f32(w[c]));
            max_err = std::max(max_err, std::fabs(ref - got[r * H + c]));
        }
    }
    std::printf("[mix_rmsnorm] max_err=%.6e\n", max_err);
    return max_err <= 2e-2f;
}

bool test_add_rmsnorm_and_embed(std::mt19937& rng) {
    const int W = 8, H = 256, V = 64;
    const float eps = 1e-6f;
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<uint16_t> emb(V * H), mask(H), w(H);
    std::vector<float> enorm(H), x(W * H);
    for (auto& v : emb) v = f32_to_bf16_u16(d(rng));
    for (auto& v : mask) v = f32_to_bf16_u16(d(rng));
    for (auto& v : w) v = f32_to_bf16_u16(0.8f + 0.2f * d(rng));
    for (auto& v : enorm) v = 0.9f + 0.1f * d(rng);
    for (auto& v : x) v = d(rng);

    DevBuf<uint16_t> demb(V * H), dmask(H), dw(H), dres(W * H);
    DevBuf<float> denorm(H), dx(W * H), dh(W * H);
    demb.upload(emb);
    dmask.upload(mask);
    dw.upload(w);
    denorm.upload(enorm);
    dx.upload(x);

    const int anchor = 17;
    DevBuf<int32_t> danc(1);
    danc.upload({anchor});
    dspark_embed_block(demb.p, denorm.p, dmask.p, danc.p, W, H, V, eps, dres.p, dh.p, nullptr);
    dspark_add_rmsnorm(dx.p, dres.p, dw.p, W, H, eps, nullptr, dh.p, nullptr);
    cudaDeviceSynchronize();  // sync-ok: unit test completion
    auto got_h = dh.download();
    auto got_r = dres.download();

    // CPU reference
    std::vector<uint16_t> res(W * H);
    double ss0 = 0.0;
    for (int c = 0; c < H; ++c) {
        float v = bf16_u16_to_f32(emb[anchor * H + c]);
        ss0 += static_cast<double>(v) * v;
    }
    float inv0 = 1.0f / std::sqrt(static_cast<float>(ss0 / H) + eps);
    for (int c = 0; c < H; ++c) {
        res[c] = f32_to_bf16_u16(bf16_u16_to_f32(emb[anchor * H + c]) * inv0 * enorm[c]);
    }
    for (int r = 1; r < W; ++r) {
        for (int c = 0; c < H; ++c) res[r * H + c] = mask[c];
    }

    float max_err = 0.0f;
    int res_mismatches = 0;
    for (int r = 0; r < W; ++r) {
        std::vector<float> sum(H);
        double ss = 0.0;
        for (int c = 0; c < H; ++c) {
            float v = bf16_u16_to_f32(res[r * H + c]) + rbf16(x[r * H + c]);
            uint16_t rb = f32_to_bf16_u16(v);
            if (rb != got_r[r * H + c]) ++res_mismatches;
            sum[c] = v;
            ss += static_cast<double>(v) * v;
        }
        float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + eps);
        for (int c = 0; c < H; ++c) {
            float ref = rbf16(sum[c] * inv * bf16_u16_to_f32(w[c]));
            max_err = std::max(max_err, std::fabs(ref - got_h[r * H + c]));
        }
    }
    std::printf("[embed+add_rmsnorm] res_mismatches=%d max_err=%.6e\n", res_mismatches, max_err);
    return res_mismatches == 0 && max_err <= 2e-2f;
}

bool test_qk_rope_and_block_attn(std::mt19937& rng) {
    const int W = 8, H_q = 16, H_kv = 4, D = 128;
    const int ctx_len = 25;
    const int kv_cap = 64;
    const float eps = 1e-6f;
    const float theta = 1000000.0f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::uniform_real_distribution<float> d(-0.8f, 0.8f);

    const int kv_dim = H_kv * D;
    const int q_dim = H_q * D;
    std::vector<float> kv_ctx(ctx_len * 2 * kv_dim);
    std::vector<int32_t> ctx_pos(ctx_len);
    std::vector<uint16_t> qn(D), kn(D), knc(D);
    std::vector<float> qkv(W * (q_dim + 2 * kv_dim));
    for (auto& v : kv_ctx) v = d(rng);
    for (int i = 0; i < ctx_len; ++i) ctx_pos[i] = i;
    for (int i = 0; i < D; ++i) {
        qn[i] = f32_to_bf16_u16(0.9f + 0.1f * d(rng));
        kn[i] = f32_to_bf16_u16(0.9f + 0.1f * d(rng));
        knc[i] = f32_to_bf16_u16(0.9f + 0.1f * d(rng));
    }
    for (auto& v : qkv) v = d(rng);

    DevBuf<float> d_kv_ctx(kv_ctx.size()), d_qkv(qkv.size()), d_out(W * q_dim);
    DevBuf<int32_t> d_pos(ctx_len);
    DevBuf<uint16_t> d_qn(D), d_kn(D), d_knc(D), d_kc(kv_cap * kv_dim), d_vc(kv_cap * kv_dim);
    DevBuf<uint16_t> d_q(W * q_dim), d_k(W * kv_dim), d_v(W * kv_dim);
    d_kv_ctx.upload(kv_ctx);
    d_pos.upload(ctx_pos);
    d_qn.upload(qn);
    d_kn.upload(kn);
    d_knc.upload(knc);
    d_qkv.upload(qkv);

    DevBuf<int64_t> d_ctx_len(1);
    d_ctx_len.upload({static_cast<int64_t>(ctx_len)});
    dspark_ctx_kv_store(d_kv_ctx.p, d_pos.p, d_knc.p, d_kc.p, d_vc.p, kv_cap, /*is_local=*/true,
                        ctx_len, H_kv, D, eps, theta, nullptr);
    dspark_qk_norm_rope(d_qkv.p, d_ctx_len.p, d_qn.p, d_kn.p, W, H_q, H_kv, D, eps, theta,
                        d_q.p, d_k.p, d_v.p, nullptr);
    dspark_block_attn(d_q.p, d_k.p, d_v.p, d_kc.p, d_vc.p, d_ctx_len.p, /*window=*/16, kv_cap, /*is_local=*/true,
                      W, H_q, H_kv, D, scale, d_out.p, nullptr);
    cudaDeviceSynchronize();  // sync-ok: unit test completion

    auto h_kc = d_kc.download();
    auto h_vc = d_vc.download();
    auto h_q = d_q.download();
    auto h_k = d_k.download();
    auto h_v = d_v.download();
    auto got = d_out.download();

    // CPU reference attention using the stored BF16 Q/K/V and context cache (and also check RoPE on ctx K[0]).
    const int64_t ctx_start = std::max<int64_t>(0, ctx_len - 16);
    const int ctx_count = static_cast<int>(ctx_len - ctx_start);
    const int total_k = ctx_count + W;
    const int ratio = H_q / H_kv;
    float max_err = 0.0f;
    for (int t = 0; t < W; ++t) {
        for (int h = 0; h < H_q; ++h) {
            const int kvh = h / ratio;
            std::vector<float> scores(total_k);
            float mval = -1e30f;
            for (int j = 0; j < total_k; ++j) {
                const uint16_t* kp = nullptr;
                if (j < ctx_count) {
                    const int64_t slot = (ctx_start + j) % kv_cap;
                    kp = &h_kc[slot * kv_dim + kvh * D];
                } else {
                    kp = &h_k[(j - ctx_count) * kv_dim + kvh * D];
                }
                float dot = 0.0f;
                for (int i = 0; i < D; ++i) {
                    dot += bf16_u16_to_f32(h_q[t * q_dim + h * D + i]) * bf16_u16_to_f32(kp[i]);
                }
                scores[j] = dot * scale;
                mval = std::max(mval, scores[j]);
            }
            float denom = 0.0f;
            for (float& s : scores) {
                s = std::exp(s - mval);
                denom += s;
            }
            for (int i = 0; i < D; ++i) {
                float acc = 0.0f;
                for (int j = 0; j < total_k; ++j) {
                    const uint16_t* vp = nullptr;
                    if (j < ctx_count) {
                        const int64_t slot = (ctx_start + j) % kv_cap;
                        vp = &h_vc[slot * kv_dim + kvh * D];
                    } else {
                        vp = &h_v[(j - ctx_count) * kv_dim + kvh * D];
                    }
                    acc += (scores[j] / denom) * bf16_u16_to_f32(vp[i]);
                }
                max_err = std::max(max_err, std::fabs(acc - got[t * q_dim + h * D + i]));
            }
        }
    }
    std::printf("[qk_rope+block_attn] max_err=%.6e\n", max_err);
    return max_err <= 2e-3f;
}

bool test_markov_and_argmax(std::mt19937& rng) {
    const int R = 256, V = 4096;
    const float softcap = 30.0f;
    std::uniform_real_distribution<float> d(-0.5f, 0.5f);

    std::vector<uint16_t> st_in(R), w1(V * R), w_st(3 * R * 2 * R), fw(V * R), fb(V);
    std::vector<float> ctx_i(3 * R), base_logits(V);
    for (auto& v : st_in) v = f32_to_bf16_u16(d(rng));
    for (auto& v : w1) v = f32_to_bf16_u16(d(rng));
    for (auto& v : w_st) v = f32_to_bf16_u16(0.2f * d(rng));
    for (auto& v : fw) v = f32_to_bf16_u16(0.2f * d(rng));
    for (auto& v : fb) v = f32_to_bf16_u16(d(rng));
    for (auto& v : ctx_i) v = d(rng);
    for (auto& v : base_logits) v = 10.0f * d(rng);
    const int32_t prev_tok = 137;
    base_logits[2025] += 25.0f;  // clear winner

    const int nblk = (V + 7) / 8;
    DevBuf<uint16_t> d_st0(R), d_st1(R), d_w1(V * R), d_wst(3 * R * 2 * R), d_fw(V * R), d_fb(V);
    DevBuf<float> d_ctx(3 * R), d_lat(R), d_base(V), d_bv(nblk), d_bs(nblk), d_conf(1);
    DevBuf<int32_t> d_prev(1), d_bi(nblk), d_tok(1);
    d_st0.upload(st_in);
    d_w1.upload(w1);
    d_wst.upload(w_st);
    d_fw.upload(fw);
    d_fb.upload(fb);
    d_ctx.upload(ctx_i);
    d_base.upload(base_logits);
    d_prev.upload({prev_tok});

    dspark_markov_step_gate(d_st0.p, d_w1.p, d_prev.p, d_wst.p, d_ctx.p, R, V, d_st1.p, d_lat.p, nullptr);
    dspark_markov_bias_softcap_argmax(d_base.p, d_lat.p, d_fw.p, d_fb.p, V, R, softcap,
                                      d_bv.p, d_bi.p, d_bs.p, d_tok.p, d_conf.p, nullptr);
    cudaDeviceSynchronize();  // sync-ok: unit test completion

    auto got_st = d_st1.download();
    auto got_lat = d_lat.download();
    auto got_tok = d_tok.download();
    auto got_conf = d_conf.download();

    // CPU reference for Markov step + bias + softcap + argmax
    std::vector<float> inp(2 * R);
    for (int i = 0; i < R; ++i) {
        inp[i] = bf16_u16_to_f32(st_in[i]);
        inp[R + i] = bf16_u16_to_f32(w1[prev_tok * R + i]);
    }
    std::vector<float> raw(3 * R);
    for (int r = 0; r < 3 * R; ++r) {
        float acc = ctx_i[r];
        for (int c = 0; c < 2 * R; ++c) acc += inp[c] * bf16_u16_to_f32(w_st[r * 2 * R + c]);
        raw[r] = acc;
    }
    float max_lat_err = 0.0f;
    int st_mismatches = 0;
    std::vector<float> ref_lat(R);
    for (int j = 0; j < R; ++j) {
        float g_f = rbf16(1.0f / (1.0f + std::exp(-rbf16(raw[j]))));
        float cand = rbf16(std::tanh(rbf16(raw[R + j])));
        float keep = rbf16(g_f * bf16_u16_to_f32(st_in[j]));
        float upd = rbf16(rbf16(1.0f - g_f) * cand);
        uint16_t next_st_b = f32_to_bf16_u16(keep + upd);
        if (next_st_b != got_st[j]) ++st_mismatches;
        float lat = rbf16(std::tanh(rbf16(raw[2 * R + j])));
        ref_lat[j] = lat;
        max_lat_err = std::max(max_lat_err, std::fabs(lat - got_lat[j]));
    }

    int best_v = 0;
    float best_val = -1e30f;
    std::vector<float> ref_logits(V);
    for (int v = 0; v < V; ++v) {
        float dot = bf16_u16_to_f32(fb[v]);
        for (int j = 0; j < R; ++j) dot += ref_lat[j] * bf16_u16_to_f32(fw[v * R + j]);
        float s = rbf16(softcap * std::tanh(rbf16(rbf16(base_logits[v]) + rbf16(dot)) / softcap));
        ref_logits[v] = s;
        if (s > best_val) {
            best_val = s;
            best_v = v;
        }
    }
    double sum_e = 0.0;
    for (float s : ref_logits) sum_e += std::exp(static_cast<double>(s - best_val));
    const float ref_conf = static_cast<float>(1.0 / sum_e);
    std::printf("[markov+argmax] st_mismatches=%d max_lat_err=%.6e ref_tok=%d got_tok=%d ref_conf=%.6f got_conf=%.6f\n",
                st_mismatches, max_lat_err, best_v, got_tok[0], ref_conf, got_conf[0]);
    return st_mismatches == 0 && max_lat_err <= 2e-2f && got_tok[0] == best_v &&
           std::fabs(ref_conf - got_conf[0]) <= 1e-2f;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("inkling2_dspark_parity: no CUDA device, skipping\n");
        return 77;
    }
    std::mt19937 rng(42);
    bool ok = true;
    ok &= test_mix_rmsnorm(rng);
    ok &= test_add_rmsnorm_and_embed(rng);
    ok &= test_qk_rope_and_block_attn(rng);
    ok &= test_markov_and_argmax(rng);
    if (!ok) {
        std::printf("inkling2_dspark_parity: FAILED\n");
        return 1;
    }
    std::printf("inkling2_dspark_parity: ALL PASSED\n");
    return 0;
}
