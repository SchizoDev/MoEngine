// tests/models/inkling2/inkling2_vision_parity.cpp - CUDA parity tests for Inkling 2 vision tower (`inkling2v`).
// Authored by Gemini (Antigravity).
#include "moengine/models/inkling2/vision_kernels.hpp"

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

bool test_gather_patches(std::mt19937& rng) {
    const int rows = 2, cols = 3, patch = 20, merge = 2;
    const int side = patch * merge;  // 40
    const int n_cells = rows * cols;
    const int n_native = n_cells * merge * merge;
    const int feat = patch * patch * 3;
    const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    const float pstd[3] = {0.26862954f, 0.2613026f, 0.2757771f};
    const float cstd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

    std::uniform_int_distribution<int> pd(-1, 255);
    std::vector<uint16_t> pix(static_cast<size_t>(n_cells) * side * side * 3);
    for (auto& v : pix) v = f32_to_bf16_u16(static_cast<float>(pd(rng)));

    DevBuf<uint16_t> d_pix(pix.size()), d_out(static_cast<size_t>(n_native) * feat);
    d_pix.upload(pix);
    vision_gather_patches(d_pix.p, rows, cols, patch, merge, mean, pstd, cstd, d_out.p, nullptr);
    cudaDeviceSynchronize();  // sync-ok: unit test completion
    auto got = d_out.download();

    int mismatches = 0;
    const int grid_w = cols * merge;
    for (int r = 0; r < n_native; ++r) {
        const int y = r / grid_w;
        const int x = r % grid_w;
        const int cell = (y / merge) * cols + (x / merge);
        const int64_t base = static_cast<int64_t>(cell) * side * side * 3 +
                             static_cast<int64_t>((y % merge) * patch) * (side * 3) +
                             static_cast<int64_t>((x % merge) * patch) * 3;
        for (int f = 0; f < feat; ++f) {
            const int py = f / (patch * 3);
            const int rem = f % (patch * 3);
            const int ch = rem % 3;
            float v = bf16_u16_to_f32(pix[base + py * side * 3 + rem]);
            v = rbf16((v / 255.0f - mean[ch]) / pstd[ch]);
            v = 2.0f * (v * cstd[ch] + mean[ch]) - 1.0f;
            if (f32_to_bf16_u16(v) != got[static_cast<size_t>(r) * feat + f]) ++mismatches;
        }
    }
    std::printf("[vision_gather_patches] mismatches=%d\n", mismatches);
    return mismatches == 0;
}

bool test_embed_tokens_and_merge(std::mt19937& rng) {
    const int rows = 2, cols = 2, merge = 2;
    const int gh = rows * merge, gw = cols * merge, src_g = 4, dim = 256;
    const int n_native = gh * gw;
    const int T = 1 + n_native;
    const float eps = 1e-5f;
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);

    std::vector<uint16_t> pe(n_native * dim), pos(src_g * src_g * dim), cls(dim), cpos(dim);
    std::vector<uint16_t> pre_w(dim), pre_b(dim), ln0_w(dim), ln0_b(dim);
    for (auto& v : pe) v = f32_to_bf16_u16(d(rng));
    for (auto& v : pos) v = f32_to_bf16_u16(d(rng));
    for (auto& v : cls) v = f32_to_bf16_u16(d(rng));
    for (auto& v : cpos) v = f32_to_bf16_u16(d(rng));
    for (int i = 0; i < dim; ++i) {
        pre_w[i] = f32_to_bf16_u16(1.0f + 0.1f * d(rng));
        pre_b[i] = f32_to_bf16_u16(0.1f * d(rng));
        ln0_w[i] = f32_to_bf16_u16(1.0f + 0.1f * d(rng));
        ln0_b[i] = f32_to_bf16_u16(0.1f * d(rng));
    }

    DevBuf<uint16_t> d_pe(pe.size()), d_pos(pos.size()), d_cls(dim), d_cpos(dim);
    DevBuf<uint16_t> d_pw(dim), d_pb(dim), d_lw(dim), d_lb(dim), d_hid(T * dim), d_nrm(T * dim);
    DevBuf<uint16_t> d_mrg(rows * cols * merge * merge * dim);
    d_pe.upload(pe);
    d_pos.upload(pos);
    d_cls.upload(cls);
    d_cpos.upload(cpos);
    d_pw.upload(pre_w);
    d_pb.upload(pre_b);
    d_lw.upload(ln0_w);
    d_lb.upload(ln0_b);

    vision_embed_tokens(d_pe.p, d_pos.p, d_cls.p, d_cpos.p, d_pw.p, d_pb.p, d_lw.p, d_lb.p,
                        gh, gw, src_g, dim, eps, d_hid.p, d_nrm.p, nullptr);
    vision_merge_2x2(d_hid.p, rows, cols, merge, dim, d_mrg.p, nullptr);
    cudaDeviceSynchronize();  // sync-ok: unit test completion
    auto got_h = d_hid.download();
    auto got_n = d_nrm.download();
    auto got_m = d_mrg.download();

    // Verify ln_pre + ln_0 on CLS row 0 and merge_2x2 exact indexing
    std::vector<float> h0(dim);
    float mean = 0.0f;
    for (int i = 0; i < dim; ++i) {
        h0[i] = rbf16(bf16_u16_to_f32(cls[i]) + bf16_u16_to_f32(cpos[i]));
        mean += h0[i];
    }
    mean /= dim;
    float var = 0.0f;
    for (float v : h0) var += (v - mean) * (v - mean);
    float rstd = 1.0f / std::sqrt(var / dim + eps);
    float max_h_err = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float ref = rbf16(bf16_u16_to_f32(pre_w[i]) * (h0[i] - mean) * rstd + bf16_u16_to_f32(pre_b[i]));
        max_h_err = std::max(max_h_err, std::fabs(ref - bf16_u16_to_f32(got_h[i])));
    }
    int mrg_mismatches = 0;
    for (int cr = 0; cr < rows; ++cr) {
        for (int cc = 0; cc < cols; ++cc) {
            const int cell = cr * cols + cc;
            for (int dy = 0; dy < merge; ++dy) {
                for (int dx = 0; dx < merge; ++dx) {
                    const int mi = dy * merge + dx;
                    const int src_row = 1 + (cr * merge + dy) * gw + (cc * merge + dx);
                    for (int i = 0; i < dim; ++i) {
                        if (got_m[(cell * merge * merge + mi) * dim + i] != got_h[src_row * dim + i]) {
                            ++mrg_mismatches;
                        }
                    }
                }
            }
        }
    }
    std::printf("[vision_embed+merge] max_h_err=%.6e mrg_mismatches=%d\n", max_h_err, mrg_mismatches);
    return max_h_err <= 2e-2f && mrg_mismatches == 0;
}

bool test_rope_attn_res_gelu(std::mt19937& rng) {
    const int gh = 4, gw = 4, T = 1 + gh * gw;
    const int nh = 16, hd = 64, dim = nh * hd;
    const float eps = 1e-5f;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::uniform_real_distribution<float> d(-0.6f, 0.6f);

    std::vector<uint16_t> qkv(T * 3 * dim), hid(T * dim), gamma(dim), lnw(dim), lnb(dim), bias(dim);
    for (auto& v : qkv) v = f32_to_bf16_u16(d(rng));
    for (auto& v : hid) v = f32_to_bf16_u16(d(rng));
    for (int i = 0; i < dim; ++i) {
        gamma[i] = f32_to_bf16_u16(0.2f * d(rng));
        lnw[i] = f32_to_bf16_u16(1.0f + 0.1f * d(rng));
        lnb[i] = f32_to_bf16_u16(0.1f * d(rng));
        bias[i] = f32_to_bf16_u16(0.2f * d(rng));
    }

    DevBuf<uint16_t> d_qkv(qkv.size()), d_att(T * dim), d_hid(hid.size()), d_nrm(T * dim);
    DevBuf<uint16_t> d_g(dim), d_lw(dim), d_lb(dim), d_b(dim);
    d_qkv.upload(qkv);
    d_hid.upload(hid);
    d_g.upload(gamma);
    d_lw.upload(lnw);
    d_lb.upload(lnb);
    d_b.upload(bias);

    vision_rotary_qk_2d(d_qkv.p, gh, gw, nh, hd, 10000.0f, nullptr);
    vision_full_attn(d_qkv.p, T, nh, hd, scale, d_att.p, nullptr);
    vision_scaled_res_norm(d_hid.p, d_att.p, d_g.p, d_lw.p, d_lb.p, T, dim, eps, d_nrm.p, nullptr);
    vision_bias_gelu_erf_bf16(d_nrm.p, d_b.p, T, dim, nullptr);
    cudaDeviceSynchronize();  // sync-ok: unit test completion

    auto h_qkv = d_qkv.download();
    auto got_att = d_att.download();
    auto got_hid = d_hid.download();
    auto got_nrm = d_nrm.download();

    // Verify 2D RoPE on CLS (row 0 -> angle 0 -> exact identity) and attention vs CPU
    int cls_rope_diff = 0;
    for (int i = 0; i < 2 * dim; ++i) {
        if (h_qkv[i] != qkv[i]) ++cls_rope_diff;
    }

    float max_att_err = 0.0f;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < nh; ++h) {
            std::vector<float> sc(T);
            float mv = -1e30f;
            for (int k = 0; k < T; ++k) {
                float dot = 0.0f;
                for (int i = 0; i < hd; ++i) {
                    dot += bf16_u16_to_f32(h_qkv[t * 3 * dim + h * hd + i]) *
                           bf16_u16_to_f32(h_qkv[k * 3 * dim + dim + h * hd + i]);
                }
                sc[k] = dot * scale;
                mv = std::max(mv, sc[k]);
            }
            float denom = 0.0f;
            for (float& s : sc) { s = std::exp(s - mv); denom += s; }
            for (int i = 0; i < hd; ++i) {
                float acc = 0.0f;
                for (int k = 0; k < T; ++k) {
                    acc += (sc[k] / denom) * bf16_u16_to_f32(h_qkv[k * 3 * dim + 2 * dim + h * hd + i]);
                }
                max_att_err = std::max(max_att_err, std::fabs(rbf16(acc) - bf16_u16_to_f32(got_att[t * dim + h * hd + i])));
            }
        }
    }

    // Verify LayerScale residual + LayerNorm + bias + erf-GELU on row 1
    std::vector<float> h1(dim);
    float mean = 0.0f;
    float max_res_err = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float ug = rbf16(bf16_u16_to_f32(got_att[dim + i]) * bf16_u16_to_f32(gamma[i]));
        h1[i] = rbf16(bf16_u16_to_f32(hid[dim + i]) + ug);
        max_res_err = std::max(max_res_err, std::fabs(h1[i] - bf16_u16_to_f32(got_hid[dim + i])));
        mean += h1[i];
    }
    mean /= dim;
    float var = 0.0f;
    for (float v : h1) var += (v - mean) * (v - mean);
    float rstd = 1.0f / std::sqrt(var / dim + eps);
    float max_gelu_err = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float n = rbf16(bf16_u16_to_f32(lnw[i]) * (h1[i] - mean) * rstd + bf16_u16_to_f32(lnb[i]));
        float xb = rbf16(n + bf16_u16_to_f32(bias[i]));
        float g = rbf16(0.5f * xb * (1.0f + std::erff(xb * 0.7071067811865475244f)));
        max_gelu_err = std::max(max_gelu_err, std::fabs(g - bf16_u16_to_f32(got_nrm[dim + i])));
    }

    std::printf("[vision_rope+attn+res+gelu] cls_diff=%d max_att=%.6e max_res=%.6e max_gelu=%.6e\n",
                cls_rope_diff, max_att_err, max_res_err, max_gelu_err);
    return cls_rope_diff == 0 && max_att_err <= 2e-2f && max_res_err == 0.0f && max_gelu_err <= 2e-2f;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("inkling2_vision_parity: no CUDA device, skipping\n");
        return 77;
    }
    std::mt19937 rng(123);
    bool ok = true;
    ok &= test_gather_patches(rng);
    ok &= test_embed_tokens_and_merge(rng);
    ok &= test_rope_attn_res_gelu(rng);
    if (!ok) {
        std::printf("inkling2_vision_parity: FAILED\n");
        return 1;
    }
    std::printf("inkling2_vision_parity: ALL PASSED\n");
    return 0;
}
