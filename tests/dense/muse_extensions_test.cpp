// tests/dense/muse_extensions_test.cpp - dense backend extensions for Muse Glimmer: centered norms, separate attention
// gate, logit softcap/output multiplier, NVFP4 token embedding gather, head_dim 128 windowed attention with per-layer
// hybrid KV (fp16 local / NVFP4 global).
#include "moengine/dense/model.hpp"
#include "moengine/kernels/dense_ops.hpp"
#include "moengine/kernels/gqa_attn.hpp"
#include "moengine/kernels/logprobs.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}
float e4m3(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 7;
    if (e == 15 && m == 7) return 0.0f;
    const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m * 0.125f, e - 7);
    return (b & 0x80) ? -v : v;
}
float lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return ((float) (s >> 8) / 16777216.0f) * 2.0f - 1.0f;
}
float max_rel(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

float bf16_rn(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&x, &u, 4);
    return x;
}

std::vector<float> cpu_window_ref(const std::vector<float>& qraw, const std::vector<float>& kraw,
                                  const std::vector<float>& v, int T, int n_head, int n_kv, int hd, int pos0,
                                  int window, int first_row, bool bf16_kv = false) {
    auto qn = [&](int t, int h, int d) {
        double ss = 0.0;
        for (int i = 0; i < hd; ++i) { double x = qraw[(size_t)(t * n_head + h) * hd + i]; ss += x * x; }
        return (double)qraw[(size_t)(t * n_head + h) * hd + d] / std::sqrt(ss / hd + 1e-5);
    };
    auto kn = [&](int t, int h, int d) {
        double ss = 0.0;
        for (int i = 0; i < hd; ++i) { double x = kraw[(size_t)(t * n_kv + h) * hd + i]; ss += x * x; }
        const double y = (double)kraw[(size_t)(t * n_kv + h) * hd + d] / std::sqrt(ss / hd + 1e-5);
        return bf16_kv ? (double)bf16_rn((float) y) : y;
    };
    const int rows = T - first_row;
    std::vector<float> out((size_t) rows * n_head * hd, 0.0f);
    const double scale = 1.0 / std::sqrt((double) hd);
    for (int t = first_row; t < T; ++t) {
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / (n_head / n_kv);
            const int lo = std::max(0, t - window + 1);
            std::vector<double> sc(t - lo + 1);
            double mx = -1e30;
            for (int p = lo; p <= t; ++p) {
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) dot += qn(t, h, d) * kn(p, kvh, d);
                sc[p - lo] = dot * scale;
                mx = std::max(mx, sc[p - lo]);
            }
            double z = 0.0;
            for (double& x : sc) { x = std::exp(x - mx); z += x; }
            for (int d = 0; d < hd; ++d) {
                double o = 0.0;
                for (int p = lo; p <= t; ++p) {
                    const float vv = v[(size_t)(p * n_kv + kvh) * hd + d];
                    o += (sc[p - lo] / z) * (bf16_kv ? (double)bf16_rn(vv) : (double)vv);
                }
                out[(size_t)((t - first_row) * n_head + h) * hd + d] = (float) o;
            }
        }
    }
    return out;
}

}  // namespace

int main() {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs < 1) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    // 1. Centered RMSNorm weights (+1 convention) and geometry acceptance.
    {
        std::vector<float> w = {0.5f, -0.25f, 0.0f, 1.0f};
        moengine::dense::centered_norm_weights(w.data(), (int64_t) w.size());
        check(w[0] == 1.5f && w[1] == 0.75f && w[2] == 1.0f && w[3] == 2.0f, "centered norm weights add one");
        moengine::dense::Geometry g;
        g.n_layers = 4; g.n_embd = 256; g.n_ff = 256; g.n_vocab = 128; g.head_dim = 128; g.n_head = 4; g.n_kv = 2;
        g.rope.rot = 128; g.rope.theta = 500000.0f;
        g.kinds = {moengine::dense::Mixer::Attention, moengine::dense::Mixer::Attention,
                   moengine::dense::Mixer::Attention, moengine::dense::Mixer::Attention};
        g.attn_window = {2048, 2048, 2048, 0};
        g.no_rope = {false, false, false, true};
        g.kv_formats = {4, 4, 4, 2};
        g.centered_norms = true;
        g.post_eps = 1e-8f;
        g.logit_scale = 1.0f;
        g.logit_softcap = 20.0f;
        check(g.check().empty(), "dense geometry accepts head_dim 128 / sliding + full / BF16+NVFP4 hybrid KV");
        moengine::dense::Geometry bad = g;
        bad.kv_formats = {4, 2};
        check(!bad.check().empty(), "dense geometry rejects a short per-layer KV format list");
        bad = g;
        bad.head_rows = 64;
        check(!bad.check().empty(), "dense geometry rejects a head narrower than the vocabulary");
        const int64_t ctx = 4096, cell16 = 1024, cell4 = 288;
        moengine::dense::Geometry all16 = g, all4 = g;
        all16.kv_formats = {4, 4, 4, 4};
        all4.kv_formats = {2, 2, 2, 2};
        const uint64_t s16 = moengine::dense::session_bytes(all16, ctx, false, 0, 0, 0, 4);
        const uint64_t sh = moengine::dense::session_bytes(g, ctx, false, 0, 0, 0, 4);
        const uint64_t s4 = moengine::dense::session_bytes(all4, ctx, false, 0, 0, 0, 4);
        check(s16 > sh && sh > s4 && s16 - sh == (uint64_t) (cell16 - cell4) * ctx,
              "dense session sizes sum each attention layer's hybrid KV format");
        check(moengine::dense::session_host_bytes(g, ctx, 0, 1024) == (uint64_t) (ctx - 1024) * (3 * cell16 + cell4),
              "dense host KV sizing sums each attention layer's hybrid format");
        // Ring-buffered sliding-window KV: beyond window + kChunk (2048 + 4096 = 6144), only the global layer grows.
        const int64_t cap_sw = 2048 + 4096;
        const int64_t long_ctx = 131072;
        const uint64_t s_cap = moengine::dense::session_bytes(g, cap_sw, false, 0, 0, 0, 4);
        const uint64_t s_long = moengine::dense::session_bytes(g, long_ctx, false, 0, 0, 0, 4);
        check(s_long - s_cap == (uint64_t) (long_ctx - cap_sw) * cell4,
              "sliding-window layers cap KV allocation at window + kChunk while global layers grow with max_context");
        check(moengine::dense::session_host_bytes(g, long_ctx, 0, 8192) == (uint64_t) (long_ctx - 8192) * cell4,
              "sliding-window layers with cap <= kv_resident allocate zero host-streamed KV");
    }
    // 2. Separate attention gate: attn * sigmoid(gate).
    {
        const int T = 3, H = 4, D = 128;
        const int n = T * H * D;
        std::vector<float> att(n), gate(n), want(n), out(n);
        uint32_t s = 123;
        for (int i = 0; i < n; ++i) { att[i] = lcg(s); gate[i] = lcg(s) * 3.0f; want[i] = att[i] / (1.0f + std::exp(-gate[i])); }
        float *da = nullptr, *dg = nullptr, *do_ = nullptr;
        cudaMalloc(&da, n * 4); cudaMalloc(&dg, n * 4); cudaMalloc(&do_, n * 4);
        cudaMemcpy(da, att.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dg, gate.data(), n * 4, cudaMemcpyHostToDevice);
        moengine::kernels::attn_gate_split(da, dg, do_, T, H, D, nullptr);
        cudaMemcpy(out.data(), do_, n * 4, cudaMemcpyDeviceToHost);
        const float err = max_rel(want, out);
        std::printf("attn_gate_split max rel %.3g\n", err);
        check(err < 2e-5f, "attn_gate_split matches sigmoid gate at head_dim 128");
        cudaFree(da); cudaFree(dg); cudaFree(do_);
    }
    // 3. Output multiplier + tanh softcap on padded head rows.
    {
        const int rows = 2, vocab = 37, padded = 48;
        std::vector<float> src(rows * padded), want(rows * vocab), got(rows * vocab);
        uint32_t s = 7;
        for (float& v : src) v = lcg(s) * 30.0f;
        const float scale = 0.196116135f, cap = 20.0f;
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < vocab; ++c) want[r * vocab + c] = cap * std::tanh(src[r * padded + c] * scale / cap);
        float *ds = nullptr, *dg = nullptr;
        cudaMalloc(&ds, (size_t) rows * padded * 4); cudaMalloc(&dg, (size_t) rows * vocab * 4);
        cudaMemcpy(ds, src.data(), (size_t) rows * padded * 4, cudaMemcpyHostToDevice);
        moengine::kernels::logits_finish(ds, padded, dg, rows, vocab, scale, cap, nullptr);
        cudaMemcpy(got.data(), dg, (size_t) rows * vocab * 4, cudaMemcpyDeviceToHost);
        const float err = max_rel(want, got);
        std::printf("logits_finish max rel %.3g\n", err);
        check(err < 2e-6f, "logits_finish copies logical vocab and applies multiplier + softcap");
        cudaFree(ds); cudaFree(dg);
    }
    // 4. NVFP4 token embedding gather from ModelOpt packed codes/scales.
    {
        const int T = 3, cols = 32, rows = 8;
        std::vector<uint8_t> codes(rows * cols / 2), scales(rows * cols / 16);
        uint32_t s = 99;
        for (uint8_t& b : codes) { s = s * 1664525u + 1013904223u; b = (uint8_t) (s >> 24); }
        for (uint8_t& b : scales) { s = s * 1664525u + 1013904223u; b = (uint8_t) (0x28 + (s >> 28)); }
        const float gs = 0.0078125f;
        std::vector<int32_t> tok = {1, 5, 2};
        std::vector<float> want(T * cols), got(T * cols);
        static const float kE2M1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                        -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                const int r = tok[t];
                const uint8_t byte = codes[(size_t) r * (cols / 2) + c / 2];
                const uint8_t nib = (c & 1) ? (byte >> 4) : (byte & 0xF);
                const float sc = e4m3(scales[(size_t) r * (cols / 16) + c / 16]);
                want[t * cols + c] = kE2M1[nib] * sc * gs;
            }
        uint8_t *dc = nullptr, *dsc = nullptr;
        int32_t* dt = nullptr;
        float *dgs = nullptr, *dout = nullptr;
        cudaMalloc(&dc, codes.size()); cudaMalloc(&dsc, scales.size()); cudaMalloc(&dt, T * 4);
        cudaMalloc(&dgs, 4); cudaMalloc(&dout, T * cols * 4);
        cudaMemcpy(dc, codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dsc, scales.data(), scales.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dt, tok.data(), T * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dgs, &gs, 4, cudaMemcpyHostToDevice);
        moengine::kernels::nvfp4_embed_rows(dc, dsc, dgs, dt, T, cols, dout, nullptr);
        cudaMemcpy(got.data(), dout, T * cols * 4, cudaMemcpyDeviceToHost);
        const float err = max_rel(want, got);
        std::printf("nvfp4_embed_rows max rel %.3g\n", err);
        check(err < 2e-6f, "nvfp4_embed_rows matches packed ModelOpt embedding decode");
        cudaFree(dc); cudaFree(dsc); cudaFree(dt); cudaFree(dgs); cudaFree(dout);
    }
    // 5. head_dim 128 causal windowed attention + NVFP4 cache via gqa_window_attn_segs.
    {
        const int T = 14, pos0 = 8, qrows = 6, n_head = 32, n_kv = 2, hd = 128, cap = 32, win = 4;
        std::vector<float> qraw(T * n_head * hd), kraw(T * n_kv * hd), v(T * n_kv * hd);
        uint32_t s = 41;
        for (float& x : qraw) x = lcg(s);
        for (float& x : kraw) x = lcg(s);
        for (float& x : v) x = lcg(s);
        const auto want = cpu_window_ref(qraw, kraw, v, T, n_head, n_kv, hd, pos0, win, pos0);
        std::vector<float> qn1(hd, 1.0f), kn1(hd, 1.0f), qout(T * n_head * hd);
        std::vector<int32_t> pos(T);
        for (int t = 0; t < T; ++t) pos[t] = t;
        float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dqout = nullptr, *dqn = nullptr, *dkn = nullptr, *dscr = nullptr, *dout = nullptr;
        int32_t* dpos = nullptr;
        uint16_t *dkc = nullptr, *dvc = nullptr;
        cudaMalloc(&dq, qraw.size() * 4); cudaMalloc(&dk, kraw.size() * 4); cudaMalloc(&dv, v.size() * 4);
        cudaMalloc(&dqout, qout.size() * 4); cudaMalloc(&dqn, hd * 4); cudaMalloc(&dkn, hd * 4);
        cudaMalloc(&dpos, T * 4); cudaMalloc(&dkc, (size_t) cap * n_kv * hd * 2);
        cudaMalloc(&dvc, (size_t) cap * n_kv * hd * 2);
        cudaMalloc(&dscr, 4 * (size_t) qrows * n_head * 64 * (hd + 2) * 4);
        cudaMalloc(&dout, (size_t) qrows * n_head * hd * 4);
        cudaMemcpy(dq, qraw.data(), qraw.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, kraw.data(), kraw.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dqn, qn1.data(), hd * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dkn, kn1.data(), hd * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dpos, pos.data(), T * 4, cudaMemcpyHostToDevice);
        moengine::kernels::RopeSpec rope;
        rope.rot = 0;
        rope.theta = 500000.0f;
        moengine::kernels::attn_qk_prepare(dq, dk, dv, dqn, dkn, 1e-5f, rope, dpos, T, n_head, n_kv, dqout, dkc, dvc,
                                           0, nullptr, hd, false, cap);
        cudaMemcpy(qout.data(), dqout, qout.size() * 4, cudaMemcpyDeviceToHost);
        moengine::kernels::KvInt8 q8{};
        moengine::kernels::GqaWindowSeg gs;
        gs.k_cache = dkc; gs.v_cache = dvc; gs.pos0 = pos0; gs.T = qrows; gs.hi = pos0 + qrows;
        gs.window = win; gs.cap = cap; gs.causal = true; gs.q8 = q8; gs.min_pos = 0;
        moengine::kernels::gqa_window_attn_segs(dqout + (size_t) pos0 * n_head * hd, n_head, n_kv, hd, &gs, 1,
                                               dscr, cap, dout, nullptr, false);
        std::vector<float> got((size_t) qrows * n_head * hd);
        cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
        const float err = max_rel(want, got);
        std::printf("gqa_window_attn_segs hd128 sliding-window max abs %.3g\n", err);
        check(err < 3e-3f, "hd128 causal sliding-window attention matches CPU reference");
        // BF16 16-bit cache path: the same sliding-window attention over a BF16 cache.
        moengine::kernels::KvInt8 bf{};
        bf.bf16 = true;
        moengine::kernels::attn_qk_prepare(dq, dk, dv, dqn, dkn, 1e-5f, rope, dpos, T, n_head, n_kv, dqout, dkc, dvc,
                                           0, nullptr, hd, false, cap, nullptr, bf);
        gs.k_cache = dkc; gs.v_cache = dvc; gs.q8 = bf; gs.window = win; gs.min_pos = 0;
        moengine::kernels::gqa_window_attn_segs(dqout + (size_t) pos0 * n_head * hd, n_head, n_kv, hd, &gs, 1,
                                               dscr, cap, dout, nullptr, false);
        std::vector<float> gotb((size_t) qrows * n_head * hd);
        cudaMemcpy(gotb.data(), dout, gotb.size() * 4, cudaMemcpyDeviceToHost);
        const auto wantb = cpu_window_ref(qraw, kraw, v, T, n_head, n_kv, hd, pos0, win, pos0, true);
        const float errb = max_rel(wantb, gotb);
        std::printf("gqa_window_attn_segs hd128 BF16 sliding-window max abs %.3g\n", errb);
        check(errb < 1.5e-2f, "hd128 BF16-cache sliding-window attention matches CPU reference");
        // NVFP4 global cache path: attn_qk_prepare + window kernel with unit-scale NVFP4 cache.
        int8_t *fk = nullptr, *fv = nullptr, *fks = nullptr, *fvs = nullptr;
        cudaMalloc(&fk, (size_t) cap * n_kv * hd / 2);
        cudaMalloc(&fv, (size_t) cap * n_kv * hd / 2);
        cudaMalloc(&fks, (size_t) cap * n_kv * hd / 16);
        cudaMalloc(&fvs, (size_t) cap * n_kv * hd / 16);
        moengine::kernels::KvInt8 f4{};
        f4.k = fk; f4.v = fv; f4.ks = (uint16_t*) fks; f4.vs = (uint16_t*) fvs; f4.fp4 = true;
        moengine::kernels::attn_qk_prepare(dq, dk, dv, dqn, dkn, 1e-5f, rope, dpos, T, n_head, n_kv, dqout, nullptr, nullptr,
                                           0, nullptr, hd, false, cap, nullptr, f4);
        gs.k_cache = nullptr; gs.v_cache = nullptr; gs.q8 = f4; gs.window = cap; gs.min_pos = 0;
        moengine::kernels::gqa_window_attn_segs(dqout + (size_t) pos0 * n_head * hd, n_head, n_kv, hd, &gs, 1, dscr, cap, dout, nullptr, false);
        std::vector<float> got4((size_t) qrows * n_head * hd);
        cudaMemcpy(got4.data(), dout, got4.size() * 4, cudaMemcpyDeviceToHost);
        const auto want_full = cpu_window_ref(qraw, kraw, v, T, n_head, n_kv, hd, pos0, cap, pos0);
        const float err4 = std::sqrt([&] {
            double e = 0.0; for (size_t i = 0; i < got4.size(); ++i) e += (got4[i] - want_full[i]) * (got4[i] - want_full[i]);
            return e / (double) got4.size();
        }());
        std::printf("gqa_window_attn_segs hd128 NVFP4 cache RMS %.3g\n", err4);
        check(err4 < 0.08f, "hd128 NVFP4-cache global attention matches CPU reference within NVFP4 error");
        cudaFree(fk); cudaFree(fv); cudaFree(fks); cudaFree(fvs);
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dqout); cudaFree(dqn); cudaFree(dkn);
        cudaFree(dpos); cudaFree(dkc); cudaFree(dvc); cudaFree(dscr); cudaFree(dout);
    }
    // 6. QK norm + full-head RoPE at head_dim 128, two-position cache, and causal attention over it.
    {
        const int T = 2, n_head = 32, n_kv = 2, hd = 128, cap = 8;
        const float eps = 1e-5f, theta = 500000.0f, qscale = 3.87f;
        std::vector<float> qraw(T * n_head * hd), kraw(T * n_kv * hd), v(T * n_kv * hd);
        uint32_t seed = 97;
        for (float& x : qraw) x = lcg(seed);
        for (float& x : kraw) x = lcg(seed);
        for (float& x : v) x = lcg(seed);
        std::vector<float> qn(hd, qscale), kn(hd, 1.0f);
        std::vector<int32_t> pos3(T * 3);
        for (int t = 0; t < T; ++t) pos3[t * 3] = pos3[t * 3 + 1] = pos3[t * 3 + 2] = t;
        auto rope_ref = [&](const std::vector<float>& raw, int t, int h, int n_h, const std::vector<float>& nw) {
            std::vector<float> y(hd);
            double ss = 0.0;
            for (int d = 0; d < hd; ++d) {
                const float x = raw[(size_t) ((t * n_h + h) * hd + d)];
                ss += (double) x * x;
            }
            const double inv = 1.0 / std::sqrt(ss / hd + eps);
            for (int d = 0; d < hd; ++d) y[d] = (float) (raw[(size_t) ((t * n_h + h) * hd + d)] * inv * nw[d]);
            const int half = hd / 2;
            for (int i = 0; i < half; ++i) {
                const double ang = (double) t * std::pow((double) theta, -2.0 * i / hd);
                const float cs = (float) std::cos(ang), sn = (float) std::sin(ang);
                const float a = y[i], b = y[i + half];
                y[i] = a * cs - b * sn;
                y[i + half] = b * cs + a * sn;
            }
            return y;
        };
        float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dqo = nullptr, *dqn = nullptr, *dkn = nullptr;
        int32_t* dp = nullptr;
        uint16_t *dkc = nullptr, *dvc = nullptr;
        float* dscr = nullptr; float* dout = nullptr;
        cudaMalloc(&dq, qraw.size() * 4); cudaMalloc(&dk, kraw.size() * 4); cudaMalloc(&dv, v.size() * 4);
        cudaMalloc(&dqo, qraw.size() * 4); cudaMalloc(&dqn, hd * 4); cudaMalloc(&dkn, hd * 4);
        cudaMalloc(&dp, T * 3 * 4); cudaMalloc(&dkc, (size_t) cap * n_kv * hd * 2);
        cudaMalloc(&dvc, (size_t) cap * n_kv * hd * 2);
        const int qrows = 1;
        cudaMalloc(&dscr, 4 * (size_t) qrows * n_head * 64 * (hd + 2) * 4);
        cudaMalloc(&dout, (size_t) qrows * n_head * hd * 4);
        cudaMemcpy(dq, qraw.data(), qraw.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, kraw.data(), kraw.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dqn, qn.data(), hd * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dkn, kn.data(), hd * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dp, pos3.data(), pos3.size() * 4, cudaMemcpyHostToDevice);
        moengine::kernels::RopeSpec rope;
        rope.rot = hd; rope.theta = theta;
        moengine::kernels::attn_qk_prepare(dq, dk, dv, dqn, dkn, eps, rope, dp, T, n_head, n_kv, dqo, dkc, dvc,
                                           0, nullptr, hd, false, cap);
        std::vector<float> qgot(qraw.size());
        std::vector<uint16_t> kc((size_t) cap * n_kv * hd), vc((size_t) cap * n_kv * hd);
        cudaMemcpy(qgot.data(), dqo, qgot.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(kc.data(), dkc, kc.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(vc.data(), dvc, vc.size() * 2, cudaMemcpyDeviceToHost);
        float qerr = 0.0f, kerr = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < n_head; ++h) {
                const auto want = rope_ref(qraw, t, h, n_head, qn);
                for (int d = 0; d < hd; ++d)
                    qerr = std::max(qerr, std::fabs(want[d] - qgot[(size_t) ((t * n_head + h) * hd + d)]));
            }
            for (int h = 0; h < n_kv; ++h) {
                const auto want = rope_ref(kraw, t, h, n_kv, kn);
                for (int d = 0; d < hd; ++d) {
                    uint16_t hb = kc[(size_t) ((t * n_kv + h) * hd + d)];
                    __half hv; std::memcpy(&hv, &hb, 2);
                    kerr = std::max(kerr, std::fabs(want[d] - __half2float(hv)));
                }
            }
        }
        std::printf("attn_qk_prepare hd128 RoPE q max abs %.3g k max abs %.3g\n", qerr, kerr);
        check(qerr < 2e-4f && kerr < 1e-3f, "hd128 QK norm + half-split RoPE matches CPU reference (cached K fp16)");
        // causal attention of row pos 1 over the two cache cells, including the rotated K.
        moengine::kernels::KvInt8 q8{};
        moengine::kernels::GqaWindowSeg gs;
        gs.k_cache = dkc; gs.v_cache = dvc; gs.pos0 = 1; gs.T = 1; gs.hi = 2;
        gs.window = 2048; gs.cap = cap; gs.causal = true; gs.q8 = q8; gs.min_pos = 0;
        moengine::kernels::gqa_window_attn_segs(dqo + (size_t) n_head * hd, n_head, n_kv, hd, &gs, 1, dscr, cap, dout, nullptr, false);
        std::vector<float> agot((size_t) n_head * hd);
        cudaMemcpy(agot.data(), dout, agot.size() * 4, cudaMemcpyDeviceToHost);
        float aerr = 0.0f;
        const double scale = 1.0 / std::sqrt((double) hd);
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / (n_head / n_kv);
            std::vector<double> sc(2);
            for (int p = 0; p < 2; ++p) {
                const auto kp = rope_ref(kraw, p, kvh, n_kv, kn);
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    __half hv; uint16_t hb = kc[(size_t) ((p * n_kv + kvh) * hd + d)];
                    std::memcpy(&hv, &hb, 2);
                    dot += (double) qgot[(size_t) ((1 * n_head + h) * hd + d)] * (double) __half2float(hv);
                }
                sc[p] = dot * scale;
            }
            double mx = std::max(sc[0], sc[1]);
            double z = std::exp(sc[0] - mx) + std::exp(sc[1] - mx);
            for (int d = 0; d < hd; ++d) {
                double o = 0.0;
                for (int p = 0; p < 2; ++p) {
                    uint16_t hb = vc[(size_t) ((p * n_kv + kvh) * hd + d)];
                    __half hv; std::memcpy(&hv, &hb, 2);
                    o += (std::exp(sc[p] - mx) / z) * (double) __half2float(hv);
                }
                aerr = std::max(aerr, (float) std::fabs(o - agot[(size_t) (h * hd + d)]));
            }
        }
        std::printf("two-token RoPE causal attention max abs %.3g\n", aerr);
        check(aerr < 5e-3f, "two-token RoPE attention over the cache matches CPU reference");
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dqo); cudaFree(dqn); cudaFree(dkn);
        cudaFree(dp); cudaFree(dkc); cudaFree(dvc); cudaFree(dscr); cudaFree(dout);
    }
    // 7. row_logprobs reads each row at the explicit logit stride (a padded output head).
    {
        const int rows = 2, nvocab = 8, stride = 16, top = 3;
        std::vector<float> logits((size_t) rows * stride, 0.0f);
        // row 0: id 2 strongest; row 1 at its padded stride: id 5 strongest (would be padding/zero at the wrong stride)
        logits[0 * stride + 2] = 10.0f;
        logits[1 * stride + 5] = 12.0f;
        logits[1 * stride + 1] = 4.0f;
        const std::vector<int32_t> picks = {0, 0};
        const size_t out_n = (size_t) rows * moengine::kernels::kLogprobStride;
        const size_t scrape_n = moengine::kernels::row_logprobs_scratch_floats(rows, nvocab);
        float *dl = nullptr, *dout = nullptr, *dscr = nullptr;
        int32_t* dp = nullptr;
        cudaMalloc(&dl, logits.size() * 4);
        cudaMalloc(&dout, out_n * 4);
        cudaMalloc(&dscr, scrape_n * 4);
        cudaMalloc(&dp, picks.size() * 4);
        cudaMemcpy(dl, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dp, picks.data(), picks.size() * 4, cudaMemcpyHostToDevice);
        moengine::kernels::row_logprobs(dl, rows, nvocab, dp, top, dout, dscr, nullptr, stride);
        std::vector<float> got(out_n);
        cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
        const int top0 = *reinterpret_cast<const int32_t*>(&got[0 * moengine::kernels::kLogprobStride + 2]);
        const int top1 = *reinterpret_cast<const int32_t*>(&got[1 * moengine::kernels::kLogprobStride + 2]);
        check(top0 == 2 && top1 == 5, "row_logprobs uses the padded head logit stride");
        cudaFree(dl); cudaFree(dout); cudaFree(dscr); cudaFree(dp);
    }
    // 8. Ring-wrapped sliding-window attention with pos_dev != nullptr at pos0 > cap (regression test for pos0=11452).
    {
        const int n_head = 4, n_kv = 2, hd = 128, T = 4;
        const int64_t window = 4096, cap = 6144, pos0 = 11452;
        std::vector<float> q((size_t) T * n_head * hd);
        std::vector<uint16_t> kc((size_t) cap * n_kv * hd), vc((size_t) cap * n_kv * hd);
        for (size_t i = 0; i < q.size(); ++i) q[i] = 0.05f * std::sin((float) (i + 1) * 0.13f);
        for (size_t i = 0; i < kc.size(); ++i) {
            const float fk = 0.05f * std::cos((float) (i + 3) * 0.07f);
            const float fv = 0.25f + 0.05f * std::sin((float) (i + 5) * 0.11f);
            uint32_t uk = 0, uv = 0;
            std::memcpy(&uk, &fk, 4);
            std::memcpy(&uv, &fv, 4);
            kc[i] = (uint16_t) ((uk + 0x7FFFu + ((uk >> 16) & 1u)) >> 16);
            vc[i] = (uint16_t) ((uv + 0x7FFFu + ((uv >> 16) & 1u)) >> 16);
        }
        float *dq = nullptr, *dscr = nullptr, *dout_host = nullptr, *dout_dev = nullptr;
        uint16_t *dkc = nullptr, *dvc = nullptr;
        int32_t *dpos = nullptr;
        const size_t scr_n = moengine::kernels::gqa_decode_scratch_floats(cap, T, n_head, hd);
        cudaMalloc(&dq, q.size() * 4);
        cudaMalloc(&dkc, kc.size() * 2);
        cudaMalloc(&dvc, vc.size() * 2);
        cudaMalloc(&dscr, scr_n * 4);
        cudaMalloc(&dout_host, q.size() * 4);
        cudaMalloc(&dout_dev, q.size() * 4);
        cudaMalloc(&dpos, 4);
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dkc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice);
        const int32_t hpos = (int32_t) pos0;
        cudaMemcpy(dpos, &hpos, 4, cudaMemcpyHostToDevice);

        moengine::kernels::KvInt8 q8{};
        q8.bf16 = true;
        moengine::kernels::GqaWindowSeg gs_host{};
        gs_host.k_cache = dkc; gs_host.v_cache = dvc;
        gs_host.pos0 = pos0; gs_host.T = T; gs_host.hi = pos0 + T;
        gs_host.window = window; gs_host.cap = cap; gs_host.causal = true; gs_host.q8 = q8; gs_host.min_pos = 0;
        gs_host.pos_dev = nullptr;
        moengine::kernels::gqa_window_attn_segs(dq, n_head, n_kv, hd, &gs_host, 1, dscr, cap, dout_host, nullptr, false);

        moengine::kernels::GqaWindowSeg gs_dev = gs_host;
        gs_dev.pos_dev = dpos;
        moengine::kernels::gqa_window_attn_segs(dq, n_head, n_kv, hd, &gs_dev, 1, dscr, cap, dout_dev, nullptr, false);

        std::vector<float> oh(q.size()), od(q.size());
        cudaMemcpy(oh.data(), dout_host, oh.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(od.data(), dout_dev, od.size() * 4, cudaMemcpyDeviceToHost);
        float diff = 0.0f, norm = 0.0f;
        for (size_t i = 0; i < oh.size(); ++i) {
            diff = std::max(diff, std::fabs(oh[i] - od[i]));
            norm = std::max(norm, std::fabs(od[i]));
        }
        std::printf("ring-wrapped pos_dev (pos0=%lld > cap=%lld) max diff %.3g (max abs %.3g)\n",
                    (long long) pos0, (long long) cap, diff, norm);
        check(diff < 1e-5f && norm > 1e-4f, "ring-wrapped sliding attention with pos_dev matches host pos0 past cap");
        cudaFree(dq); cudaFree(dkc); cudaFree(dvc); cudaFree(dscr);
        cudaFree(dout_host); cudaFree(dout_dev); cudaFree(dpos);
    }
    // 9. gqa_prompt_attn_hd128 Tensor Core FlashAttention parity vs gqa_window_attn_segs (BF16 ring-wrap + NVFP4).
    {
        const int n_head = 32, n_kv = 4, hd = 128, T = 73;
        const int64_t window = 2048, cap = 4096, pos0 = 7000;
        std::vector<float> q((size_t) T * n_head * hd);
        std::vector<uint16_t> kc((size_t) cap * n_kv * hd), vc((size_t) cap * n_kv * hd);
        for (size_t i = 0; i < q.size(); ++i) q[i] = 0.08f * std::sin((float) (i + 1) * 0.13f);
        for (size_t i = 0; i < kc.size(); ++i) {
            const float fk = 0.08f * std::cos((float) (i + 3) * 0.07f);
            const float fv = 0.20f + 0.08f * std::sin((float) (i + 5) * 0.11f);
            uint32_t uk = 0, uv = 0;
            std::memcpy(&uk, &fk, 4);
            std::memcpy(&uv, &fv, 4);
            kc[i] = (uint16_t) ((uk + 0x7FFFu + ((uk >> 16) & 1u)) >> 16);
            vc[i] = (uint16_t) ((uv + 0x7FFFu + ((uv >> 16) & 1u)) >> 16);
        }
        float *dq = nullptr, *dscr = nullptr, *dout_ref = nullptr, *dout_tc = nullptr;
        uint16_t *dkc = nullptr, *dvc = nullptr;
        const size_t scr_n = moengine::kernels::gqa_decode_scratch_floats(cap, T, n_head, hd);
        cudaMalloc(&dq, q.size() * 4);
        cudaMalloc(&dkc, kc.size() * 2);
        cudaMalloc(&dvc, vc.size() * 2);
        cudaMalloc(&dscr, scr_n * 4);
        cudaMalloc(&dout_ref, q.size() * 4);
        cudaMalloc(&dout_tc, q.size() * 4);
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dkc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice);

        moengine::kernels::KvInt8 q8{};
        q8.bf16 = true;
        moengine::kernels::GqaWindowSeg gs{};
        gs.k_cache = dkc; gs.v_cache = dvc;
        gs.pos0 = pos0; gs.T = T; gs.hi = pos0 + T;
        gs.window = window; gs.cap = cap; gs.causal = true; gs.q8 = q8; gs.min_pos = 0;
        moengine::kernels::gqa_window_attn_segs(dq, n_head, n_kv, hd, &gs, 1, dscr, cap, dout_ref, nullptr, true);
        moengine::kernels::gqa_prompt_attn_hd128(dq, dkc, dvc, n_head, n_kv, pos0, T, window, cap, dout_tc, nullptr, q8);

        std::vector<float> oref(q.size()), otc(q.size());
        cudaMemcpy(oref.data(), dout_ref, oref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(otc.data(), dout_tc, otc.size() * 4, cudaMemcpyDeviceToHost);
        float diff_bf16 = 0.0f;
        for (size_t i = 0; i < oref.size(); ++i) diff_bf16 = std::max(diff_bf16, std::fabs(oref[i] - otc[i]));
        std::printf("prompt_hd128 BF16 ring-wrap (T=%d pos0=%lld) max diff %.3g\n", T, (long long) pos0, diff_bf16);
        check(diff_bf16 < 2e-3f, "gqa_prompt_attn_hd128 BF16 ring-wrapped matches gqa_window_attn_segs");

        // NVFP4 KV parity test
        const int64_t f4_cap = 512, f4_pos0 = 256;
        std::vector<uint8_t> fk((size_t) f4_cap * n_kv * (hd / 2)), fv((size_t) f4_cap * n_kv * (hd / 2));
        std::vector<uint8_t> fks((size_t) f4_cap * n_kv * (hd / 16)), fvs((size_t) f4_cap * n_kv * (hd / 16));
        for (size_t i = 0; i < fk.size(); ++i) {
            fk[i] = (uint8_t) ((i * 37u + 11u) & 0xFFu);
            fv[i] = (uint8_t) ((i * 53u + 7u) & 0xFFu);
        }
        for (size_t i = 0; i < fks.size(); ++i) {
            fks[i] = (uint8_t) (0x28u + (i % 16u));   // valid E4M3 scales around ~0.06..0.5
            fvs[i] = (uint8_t) (0x28u + ((i + 5u) % 16u));
        }
        uint8_t *dfk = nullptr, *dfv = nullptr, *dfks = nullptr, *dfvs = nullptr;
        cudaMalloc(&dfk, fk.size()); cudaMalloc(&dfv, fv.size());
        cudaMalloc(&dfks, fks.size()); cudaMalloc(&dfvs, fvs.size());
        cudaMemcpy(dfk, fk.data(), fk.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dfv, fv.data(), fv.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dfks, fks.data(), fks.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dfvs, fvs.data(), fvs.size(), cudaMemcpyHostToDevice);

        moengine::kernels::KvInt8 q4{};
        q4.k = reinterpret_cast<int8_t*>(dfk);
        q4.v = reinterpret_cast<int8_t*>(dfv);
        q4.ks = reinterpret_cast<uint16_t*>(dfks);
        q4.vs = reinterpret_cast<uint16_t*>(dfvs);
        q4.fp4 = true;
        gs.k_cache = nullptr; gs.v_cache = nullptr;
        gs.pos0 = f4_pos0; gs.T = T; gs.hi = f4_pos0 + T;
        gs.window = f4_cap; gs.cap = f4_cap; gs.causal = true; gs.q8 = q4; gs.min_pos = 0;
        moengine::kernels::gqa_window_attn_segs(dq, n_head, n_kv, hd, &gs, 1, dscr, f4_cap, dout_ref, nullptr, true);
        moengine::kernels::gqa_prompt_attn_hd128(dq, nullptr, nullptr, n_head, n_kv, f4_pos0, T, f4_cap, f4_cap, dout_tc, nullptr, q4);

        cudaMemcpy(oref.data(), dout_ref, oref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(otc.data(), dout_tc, otc.size() * 4, cudaMemcpyDeviceToHost);
        float diff_f4 = 0.0f;
        for (size_t i = 0; i < oref.size(); ++i) diff_f4 = std::max(diff_f4, std::fabs(oref[i] - otc[i]));
        std::printf("prompt_hd128 NVFP4 (T=%d pos0=%lld) max diff %.3g\n", T, (long long) f4_pos0, diff_f4);
        check(diff_f4 < 2e-3f, "gqa_prompt_attn_hd128 NVFP4 matches gqa_window_attn_segs");

        cudaFree(dfk); cudaFree(dfv); cudaFree(dfks); cudaFree(dfvs);
        cudaFree(dq); cudaFree(dkc); cudaFree(dvc); cudaFree(dscr);
        cudaFree(dout_ref); cudaFree(dout_tc);
    }
    // 10. Native BF16 MMA decode (NTL=1 and NTL=2) and prompt_hd128 vs FP64 CPU reference.
    {
        const int n_head = 32, n_kv = 2, hd = 128, total_tok = 96;
        std::vector<float> qraw((size_t) total_tok * n_head * hd);
        std::vector<float> kraw((size_t) total_tok * n_kv * hd);
        std::vector<float> vraw((size_t) total_tok * n_kv * hd);
        uint32_t s = 2026;
        for (float& x : qraw) x = lcg(s) * 0.75f;
        for (float& x : kraw) x = lcg(s) * 0.75f;
        for (float& x : vraw) x = lcg(s) * 0.75f;
        std::vector<float> ones(hd, 1.0f);
        std::vector<int32_t> pos(total_tok);
        for (int t = 0; t < total_tok; ++t) pos[t] = t;

        float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dqo = nullptr, *dn1 = nullptr;
        float *dscr = nullptr, *dout_dec1 = nullptr, *dout_dec4 = nullptr, *dout_p = nullptr;
        int32_t* dpos = nullptr;
        uint16_t *dkc = nullptr, *dvc = nullptr;
        const size_t scr_n = moengine::kernels::gqa_decode_scratch_floats(1024, 4, n_head, hd);
        cudaMalloc(&dq, qraw.size() * 4); cudaMalloc(&dk, kraw.size() * 4); cudaMalloc(&dv, vraw.size() * 4);
        cudaMalloc(&dqo, qraw.size() * 4); cudaMalloc(&dn1, hd * 4); cudaMalloc(&dpos, total_tok * 4);
        cudaMalloc(&dkc, (size_t) total_tok * n_kv * hd * 2);
        cudaMalloc(&dvc, (size_t) total_tok * n_kv * hd * 2);
        cudaMalloc(&dscr, scr_n * 4);
        cudaMalloc(&dout_dec1, (size_t) n_head * hd * 4);
        cudaMalloc(&dout_dec4, (size_t) 4 * n_head * hd * 4);
        cudaMalloc(&dout_p, (size_t) 64 * n_head * hd * 4);
        cudaMemcpy(dq, qraw.data(), qraw.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, kraw.data(), kraw.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, vraw.data(), vraw.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dn1, ones.data(), hd * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dpos, pos.data(), total_tok * 4, cudaMemcpyHostToDevice);

        moengine::kernels::RopeSpec rope{};
        rope.rot = 0;
        rope.theta = 500000.0f;
        moengine::kernels::KvInt8 bf{};
        bf.bf16 = true;
        moengine::kernels::attn_qk_prepare(dq, dk, dv, dn1, dn1, 1e-5f, rope, dpos, total_tok, n_head, n_kv, dqo,
                                           dkc, dvc, 0, nullptr, hd, false, 0, nullptr, bf);

        // NTL=1 (T=1, pos0=95)
        moengine::kernels::GqaWindowSeg gs{};
        gs.k_cache = dkc; gs.v_cache = dvc; gs.pos0 = total_tok - 1; gs.T = 1; gs.hi = total_tok;
        gs.window = total_tok; gs.cap = total_tok; gs.causal = true; gs.q8 = bf; gs.min_pos = 0;
        moengine::kernels::gqa_window_attn_segs(dqo + (size_t) (total_tok - 1) * n_head * hd, n_head, n_kv, hd, &gs, 1,
                                               dscr, total_tok, dout_dec1, nullptr, false);
        // NTL=2 (T=4, wide=true, pos0=92)
        gs.pos0 = total_tok - 4; gs.T = 4; gs.hi = total_tok;
        moengine::kernels::gqa_window_attn_segs(dqo + (size_t) (total_tok - 4) * n_head * hd, n_head, n_kv, hd, &gs, 1,
                                               dscr, total_tok, dout_dec4, nullptr, true);
        // prompt_hd128 (T=64, pos0=32)
        moengine::kernels::gqa_prompt_attn_hd128(dqo + (size_t) 32 * n_head * hd, dkc, dvc, n_head, n_kv, 32, 64,
                                                 total_tok, total_tok, dout_p, nullptr, bf);

        std::vector<float> o1((size_t) n_head * hd), o4((size_t) 4 * n_head * hd), op((size_t) 64 * n_head * hd);
        cudaMemcpy(o1.data(), dout_dec1, o1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(o4.data(), dout_dec4, o4.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(op.data(), dout_p, op.size() * 4, cudaMemcpyDeviceToHost);

        const auto ref1 = cpu_window_ref(qraw, kraw, vraw, total_tok, n_head, n_kv, hd, total_tok - 1, total_tok, total_tok - 1, true);
        const auto ref4 = cpu_window_ref(qraw, kraw, vraw, total_tok, n_head, n_kv, hd, total_tok - 4, total_tok, total_tok - 4, true);
        const auto refp = cpu_window_ref(qraw, kraw, vraw, total_tok, n_head, n_kv, hd, 32, total_tok, 32, true);
        const float e1 = max_rel(ref1, o1), e4 = max_rel(ref4, o4), ep = max_rel(refp, op);
        std::printf("BF16-KV MMA max abs vs FP64 ref: dec(T=1)=%.3g dec(T=4,NTL2)=%.3g prompt(T=64)=%.3g\n", e1, e4, ep);
        check(e1 < 1e-2f && e4 < 1e-2f && ep < 1e-2f, "BF16-KV MMA decode (NTL1/NTL2) and prompt_hd128 match FP64 ref");

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dqo); cudaFree(dn1); cudaFree(dpos);
        cudaFree(dkc); cudaFree(dvc); cudaFree(dscr);
        cudaFree(dout_dec1); cudaFree(dout_dec4); cudaFree(dout_p);
    }
    // 11. gqa_prompt_attn_hd128_seg (multi-segment bounded-VRAM FlashAttention) vs single-shot gqa_prompt_attn_hd128.
    {
        const int n_head = 32, n_kv = 2, hd = 128, T = 96;
        const int64_t pos0 = 320, total_keys = pos0 + T;   // 416 keys across multiple segments (incl. segs > early qpos)
        std::vector<float> q((size_t) T * n_head * hd);
        std::vector<uint16_t> kc((size_t) total_keys * n_kv * hd), vc((size_t) total_keys * n_kv * hd);
        for (size_t i = 0; i < q.size(); ++i) q[i] = 0.09f * std::sin((float) (i + 1) * 0.17f);
        for (size_t i = 0; i < kc.size(); ++i) {
            const float fk = 0.09f * std::cos((float) (i + 3) * 0.07f);
            const float fv = 0.15f + 0.09f * std::sin((float) (i + 5) * 0.11f);
            uint32_t uk = 0, uv = 0;
            std::memcpy(&uk, &fk, 4); std::memcpy(&uv, &fv, 4);
            kc[i] = (uint16_t) ((uk + 0x7FFFu + ((uk >> 16) & 1u)) >> 16);
            vc[i] = (uint16_t) ((uv + 0x7FFFu + ((uv >> 16) & 1u)) >> 16);
        }
        float *dq = nullptr, *dout_ref = nullptr, *dout_seg = nullptr, *dml = nullptr;
        uint16_t *dkc = nullptr, *dvc = nullptr;
        cudaMalloc(&dq, q.size() * 4);
        cudaMalloc(&dkc, kc.size() * 2);
        cudaMalloc(&dvc, vc.size() * 2);
        cudaMalloc(&dout_ref, q.size() * 4);
        cudaMalloc(&dout_seg, q.size() * 4);
        cudaMalloc(&dml, (size_t) 2 * T * n_head * 4);
        cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dkc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice);

        moengine::kernels::KvInt8 bf{};
        bf.bf16 = true;
        moengine::kernels::gqa_prompt_attn_hd128(dq, dkc, dvc, n_head, n_kv, pos0, T, total_keys, total_keys,
                                                 dout_ref, nullptr, bf);
        // Split across 4 segments of 128 keys (128, 128, 128, 32): last segment has n_tiles==0 for early query blocks!
        const int64_t seg_sz = 128;
        const size_t kv_row = (size_t) n_kv * hd;
        for (int64_t s0 = 0, si = 0; s0 < total_keys; s0 += seg_sz, ++si) {
            const int64_t s1 = std::min<int64_t>(total_keys, s0 + seg_sz);
            moengine::kernels::gqa_prompt_attn_hd128_seg(
                dq, dkc + (size_t) s0 * kv_row, dvc + (size_t) s0 * kv_row, n_head, n_kv, pos0, T, s0, s1,
                si == 0, s1 >= total_keys, dout_seg, dml, nullptr, bf);
        }
        std::vector<float> oref(q.size()), oseg(q.size());
        cudaMemcpy(oref.data(), dout_ref, oref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(oseg.data(), dout_seg, oseg.size() * 4, cudaMemcpyDeviceToHost);
        const float diff_seg = max_rel(oref, oseg);
        std::printf("prompt_hd128_seg BF16 4-seg vs single-shot max diff %.3g\n", diff_seg);
        check(diff_seg < 1e-4f, "gqa_prompt_attn_hd128_seg 4-segment matches single-shot gqa_prompt_attn_hd128");

        cudaFree(dq); cudaFree(dkc); cudaFree(dvc);
        cudaFree(dout_ref); cudaFree(dout_seg); cudaFree(dml);
    }
    // 12. kv_copy_tail device-pos_dev vectorized copy + max_cells clamp + dst_cell_offset.
    {
        const int64_t cell_bytes = 512, n_src = 40, n_dst = 48;
        std::vector<uint8_t> hk((size_t) n_src * cell_bytes), hv((size_t) n_src * cell_bytes);
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = (uint8_t) ((i * 29u + 3u) & 0xFFu);
            hv[i] = (uint8_t) ((i * 43u + 17u) & 0xFFu);
        }
        uint8_t *dks = nullptr, *dvs = nullptr, *dkd = nullptr, *dvd = nullptr;
        int32_t* dpos = nullptr;
        cudaMalloc(&dks, hk.size()); cudaMalloc(&dvs, hv.size());
        cudaMalloc(&dkd, (size_t) n_dst * cell_bytes); cudaMalloc(&dvd, (size_t) n_dst * cell_bytes);
        cudaMalloc(&dpos, 4);
        cudaMemcpy(dks, hk.data(), hk.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dvs, hv.data(), hv.size(), cudaMemcpyHostToDevice);
        cudaMemset(dkd, 0xAA, (size_t) n_dst * cell_bytes);
        cudaMemset(dvd, 0x55, (size_t) n_dst * cell_bytes);
        const int32_t p0 = 28;
        cudaMemcpy(dpos, &p0, 4, cudaMemcpyHostToDevice);
        // Copy cells [16, min(36, 28 + 12) = 36) into dst starting at cell 20 (clamping past max_cells=36).
        moengine::kernels::kv_copy_tail(dks, dvs, dkd, dvd, cell_bytes, 16, 0, dpos, 12, 36, 20, nullptr);
        std::vector<uint8_t> gk((size_t) n_dst * cell_bytes), gv((size_t) n_dst * cell_bytes);
        cudaMemcpy(gk.data(), dkd, gk.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(gv.data(), dvd, gv.size(), cudaMemcpyDeviceToHost);
        bool ok = true;
        for (int64_t c = 0; c < n_dst && ok; ++c) {
            for (int64_t b = 0; b < cell_bytes; ++b) {
                const uint8_t ek = (c >= 20 && c < 40) ? hk[(size_t) ((c - 20 + 16) * cell_bytes + b)] : 0xAAu;
                const uint8_t ev = (c >= 20 && c < 40) ? hv[(size_t) ((c - 20 + 16) * cell_bytes + b)] : 0x55u;
                if (gk[(size_t) (c * cell_bytes + b)] != ek || gv[(size_t) (c * cell_bytes + b)] != ev) {
                    ok = false;
                    break;
                }
            }
        }
        check(ok, "kv_copy_tail copies exact [from_cell, min(max_cells, *pos_dev + T)) to dst_cell_offset");
        cudaFree(dks); cudaFree(dvs); cudaFree(dkd); cudaFree(dvd); cudaFree(dpos);
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
