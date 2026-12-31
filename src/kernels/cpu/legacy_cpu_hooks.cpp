// src/kernels/cpu/native_expert.cpp - native (GGUF-form) experts on the CPU through the extracted ggml dot products.
// See the header.  The activation quantizers and the row dot products here are ggml's (src/kernels/cpu/ggml), so an
// IQ expert computes what llama.cpp's CPU backend computes for it.
#include "moengine/kernels/cpu/legacy_cpu_hooks.hpp"
#include "moengine/kernels/cpu/native_expert.hpp"
#include "moengine/core/quant_types.hpp"
#if defined(MOENGINE_PLUGIN_EXL3)
#include "moengine/kernels/cpu/exl3_cpu.hpp"
#endif
#include "moengine/kernels/cpu/expert.hpp"
#include "moengine/kernels/cpu/neon.hpp"
#include "moengine/kernels/cpu/iq_avx512.hpp"
#include "moengine/kernels/cpu/iq_avx2.hpp"
#include "moengine/kernels/cpu/iq1_avx2.hpp"
#include "moengine/kernels/cpu/kq_avx2.hpp"
#include "moengine/kernels/cpu/nvfp4_avx512.hpp"
#include "moengine/kernels/cpu/nvfp4_avx2.hpp"
#include "moengine/kernels/cpu/fp32_act_cpu.hpp"
#include "moengine/kernels/cpu/mxfp4_avx2.hpp"
#include "moengine/kernels/cpu/expert_layout.hpp"
#include "moengine/kernels/cpu/swiglu.hpp"
#include "moengine/log.hpp"
#include "moengine/platform/compiler.hpp"

#include "moengine/ggml/ggml.h"

#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace moengine::kernels::cpu {
namespace {

const ggml_type_traits_cpu* traits(int type) { return ggml_get_type_traits_cpu((ggml_type) type); }

SwiGlu glu_of(const NativeFmt& f) { return {f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu}; }

// The gate/up rows through ggml's single-token dot, then the layer's SwiGLU.
void gu_rows_ggml(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                  int r1, float sg, float su) {
    const SwiGlu glu = glu_of(f);
    const ggml_vec_dot_t dot = traits(f.gu_type)->vec_dot, dot_u = traits(f.up_type)->vec_dot;
    const int n = (int) f.n_embd;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * f.gu_row;
        const uint8_t* ur = blob + f.up_off + (size_t) r * f.up_row;
        for (int t = 0; t < nt; ++t) {
            float g = 0.f, u = 0.f;
            dot(n, &g, 0, gr, 0, act[t], 0, 1);
            dot_u(n, &u, 0, ur, 0, act[t], 0, 1);
            if (f.tail) {
                g *= sg;
                u *= su;
            }
            ff[t][r] = swiglu(glu, g, u);
        }
    }
}

// A layer whose gate and up types differ: each half through a multi-token row kernel (`rows`: iq512_rows or
// iq256_rows), then native_gu_rows' SwiGLU expression.  A token's dots are the uniform layers' bits for each type.
template<typename Rows>
void gu_rows_mixed(Rows rows, const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                   int r0, int r1) {
    constexpr int kTile = 64, kTok = 8;
    float ub[kTok][kTile];
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        for (int a = r0; a < r1; a += kTile) {
            const int b = a + kTile < r1 ? a + kTile : r1;
            float* up[kTok];
            for (int t = 0; t < m; ++t) up[t] = ub[t];
            rows(f.gu_type, blob, f.gu_row, (int) f.n_embd, act + t0, m, ff + t0, a, b);
            rows(f.up_type, blob + f.up_off + (size_t) a * f.up_row, f.up_row, (int) f.n_embd, act + t0, m, up, 0, b - a);
            for (int t = 0; t < m; ++t)
                for (int r = a; r < b; ++r) {
                    const float g = ff[t0 + t][r], u = ub[t][r - a];
                    ff[t0 + t][r] = (g / (1.f + std::exp(-g))) * u;
                }
        }
    }
}

bool kq256_kquant(int type) noexcept {
    return type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_Q6_K;
}

bool kq256_use_type(int type, int nt, bool avx2, bool avx512) noexcept {
    if (!avx2 || nt < 2) return false;
    if (kq256_kquant(type)) return true;
    if (type == GGML_TYPE_Q5_1) return !avx512 || nt >= 3;
    if (type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q8_0) return !avx512;
    return false;
}

void gu_rows_kq(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const SwiGlu glu = glu_of(f);
    constexpr int kTile = 64, kTok = 8;
    float ub[kTok][kTile];
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        for (int a = r0; a < r1; a += kTile) {
            const int b = a + kTile < r1 ? a + kTile : r1;
            float* up[kTok];
            for (int t = 0; t < m; ++t) up[t] = ub[t];
            kq256_rows(f.gu_type, blob, f.gu_row, (int) f.n_embd, act + t0, m, ff + t0, a, b);
            kq256_rows(f.up_type, blob + f.up_off + (size_t) a * f.up_row, f.up_row, (int) f.n_embd, act + t0, m, up, 0,
                       b - a);
            for (int t = 0; t < m; ++t)
                for (int r = a; r < b; ++r) ff[t0 + t][r] = swiglu(glu, ff[t0 + t][r], ub[t][r - a]);
        }
    }
}

// Bit-exact AVX2 multi-token gate/up for IQ2/IQ3/IQ4_XS layers with clamped, softcapped, or GELU activations.
void gu_rows_iq_exact_256(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                          int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    const SwiGlu glu = glu_of(f);
    constexpr int kTile = 64, kTok = 6;
    float ub[kTok][kTile];
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        const int m = rem >= 7 ? 4 : rem;
        for (int a = r0; a < r1; a += kTile) {
            const int b = a + kTile < r1 ? a + kTile : r1;
            float* up[kTok];
            for (int t = 0; t < m; ++t) up[t] = ub[t];
            iq_exact_256_rows(f.gu_type, blob, f.gu_row, (int) f.n_embd, act + t0, m, ff + t0, a, b);
            iq_exact_256_rows(f.up_type, blob + f.up_off + (size_t) a * f.up_row, f.up_row, (int) f.n_embd, act + t0, m,
                              up, 0, b - a);
            for (int t = 0; t < m; ++t)
                for (int r = a; r < b; ++r) ff[t0 + t][r] = swiglu(glu, ff[t0 + t][r], ub[t][r - a]);
        }
        t0 += m;
    }
}

void gu_rows_iq1_256(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                     int r0, int r1) {
    const SwiGlu glu = glu_of(f);
    constexpr int kTile = 64, kTok = 8;
    float ub[kTok][kTile];
    for (int t0 = 0; t0 < nt; t0 += kTok) {
        const int m = nt - t0 < kTok ? nt - t0 : kTok;
        for (int a = r0; a < r1; a += kTile) {
            const int b = a + kTile < r1 ? a + kTile : r1;
            float* up[kTok];
            for (int t = 0; t < m; ++t) up[t] = ub[t];
            iq1_256_rows(f.gu_type, blob, f.gu_row, (int) f.n_embd, act + t0, m, ff + t0, a, b);
            iq1_256_rows(f.up_type, blob + f.up_off + (size_t) a * f.up_row, f.up_row, (int) f.n_embd, act + t0, m, up,
                         0, b - a);
            for (int t = 0; t < m; ++t)
                for (int r = a; r < b; ++r) ff[t0 + t][r] = swiglu(glu, ff[t0 + t][r], ub[t][r - a]);
        }
    }
}

// MXFP8 (type 46) rows: each token's activation is converted once, a weight block decoded once for every token of the
// call (the vec_dot of the table is single-token), and each token's dot is that vec_dot's bits.  `out[t][r]`, r in [r0, r1).
constexpr int kMx8Tok = 8;
struct Mx8Act {
    float* p[kMx8Tok];
    Mx8Act(const void* const* act, int m, int n) {
        thread_local std::vector<float> buf;   // one set per pool worker, grown to the widest row it has met
        const size_t per = (size_t) (n / 128) * GGML_MXFP8_PREP_BLOCK;
        if (buf.size() < (size_t) m * per) buf.resize((size_t) kMx8Tok * per);
        for (int t = 0; t < m; ++t) {
            p[t] = buf.data() + (size_t) t * per;
            ggml_mxfp8_q8_0_prep(n, act[t], p[t]);
        }
    }
};

void mx8_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff, int r0,
                 int r1) {
    const SwiGlu glu = glu_of(f);
    const int n = (int) f.n_embd;
    thread_local std::vector<float> ub((size_t) kMx8Tok * (size_t) kNativeMaxFF);
    for (int t0 = 0; t0 < nt; t0 += kMx8Tok) {
        const int m = nt - t0 < kMx8Tok ? nt - t0 : kMx8Tok;
        Mx8Act a(act + t0, m, n);
        float* up[kMx8Tok];
        for (int t = 0; t < m; ++t) up[t] = ub.data() + (size_t) t * kNativeMaxFF;
        ggml_mxfp8_q8_0_rows(n, blob, f.gu_row, a.p, m, ff + t0, r0, r1);
        ggml_mxfp8_q8_0_rows(n, blob + f.up_off, f.up_row, a.p, m, up, r0, r1);
        for (int t = 0; t < m; ++t)
            for (int r = r0; r < r1; ++r) ff[t0 + t][r] = swiglu(glu, ff[t0 + t][r], up[t][r]);
    }
}

void mx8_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out, int r0,
                   int r1) {
    const int n = (int) f.n_ffk;
    for (int t0 = 0; t0 < nt; t0 += kMx8Tok) {
        const int m = nt - t0 < kMx8Tok ? nt - t0 : kMx8Tok;
        Mx8Act a(hq + t0, m, n);
        ggml_mxfp8_q8_0_rows(n, blob + f.down_off, f.d_row, a.p, m, out + t0, r0, r1);
    }
}

// Portable scalar FP32-activation dots for NVFP4 (40) & FP8_B128 (47) (ARM64 / non-AVX2 fallback).
constexpr float kFp4LutScalar[16] = {
    0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
};

inline float nvfp4_scale_scalar(uint8_t x) noexcept {
    const uint32_t v = x & 0x7Fu;
    if (v == 0x7Fu) return 0.0f;
    const uint32_t e = v >> 3, m = v & 7u;
    if (e == 0u) return (float) m * (1.0f / 1024.0f);
    const uint32_t bits = ((e + 119u) << 23) | (m << 20);
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline const float* e4m3_lut_scalar() noexcept {
    static const struct Table {
        float v[256];
        Table() {
            for (int i = 0; i < 256; ++i) {
                const int s = (i >> 7) & 1;
                const int e = (i >> 3) & 15;
                const int m = i & 7;
                float val = 0.0f;
                if (e == 15 && m == 7) val = 0.0f;
                else if (e == 0) val = (float) m * (1.0f / 512.0f);
                else {
                    const uint32_t bits = ((uint32_t) (e + 120) << 23) | ((uint32_t) m << 20);
                    std::memcpy(&val, &bits, 4);
                }
                v[i] = s ? -val : val;
            }
        }
    } kTab;
    return kTab.v;
}

inline float dot_nvfp4_f32_scalar(const uint8_t* row, int n, const float* x) noexcept {
    const int nb = n / 64;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 36;
        const uint8_t* qs = blk + 4;
        for (int sb = 0; sb < 4; ++sb) {
            const float d = nvfp4_scale_scalar(blk[sb]);
            const uint8_t* q = qs + sb * 8;
            const float* xp = x + b * 64 + sb * 16;
            float s = 0.0f;
            for (int j = 0; j < 8; ++j) {
                s += kFp4LutScalar[q[j] & 0xFu] * xp[j];
                s += kFp4LutScalar[q[j] >> 4] * xp[j + 8];
            }
            sum += s * d;
        }
    }
    return sum;
}

inline float dot_fp8_b128_f32_scalar(const uint8_t* row, int n, const float* x) noexcept {
    const float* lut = e4m3_lut_scalar();
    const int nb = n / 128;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 132;
        float d = 0.0f;
        std::memcpy(&d, blk, 4);
        const uint8_t* qs = blk + 4;
        const float* xp = x + b * 128;
        float s = 0.0f;
        for (int j = 0; j < 128; ++j) s += lut[qs[j]] * xp[j];
        sum += s * d;
    }
    return sum;
}

inline float dot_bf16_f32_scalar(const uint8_t* row, int n, const float* x) noexcept {
    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        uint16_t raw = 0;
        std::memcpy(&raw, row + (size_t) j * 2u, 2);
        const uint32_t bits = (uint32_t) raw << 16;
        float w = 0.0f;
        std::memcpy(&w, &bits, 4);
        sum += w * x[j];
    }
    return sum;
}

void fp32_gu_rows(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* ff,
                  int r0, int r1, float sg, float su) {
    const SwiGlu glu = glu_of(f);
    const int n = (int) f.n_embd;
    if constexpr (!platform::kArm64) {
        static const bool avx512 = cpu_avx512_ok();
        static const bool avx2 = cpu_avx2_ok();
        if (f.gu_type == GGML_TYPE_NVFP4) {
            if (avx512) { fp32_nvfp4_gu_rows_avx512(blob, f.gu_row, f.up_off, n, sg, su, glu, act, nt, ff, r0, r1); return; }
            if (avx2)   { fp32_nvfp4_gu_rows_avx2(blob, f.gu_row, f.up_off, n, sg, su, glu, act, nt, ff, r0, r1); return; }
        } else if (f.gu_type == GGML_TYPE_FP8_B128) {
            if (avx512) { fp32_fp8_b128_gu_rows_avx512(blob, f.gu_row, f.up_off, n, glu, act, nt, ff, r0, r1); return; }
            if (avx2)   { fp32_fp8_b128_gu_rows_avx2(blob, f.gu_row, f.up_off, n, glu, act, nt, ff, r0, r1); return; }
        } else if (f.gu_type == GGML_TYPE_BF16) {
            if (avx512 && (n & 15) == 0) { fp32_bf16_gu_rows_avx512(blob, f.gu_row, f.up_off, n, glu, act, nt, ff, r0, r1); return; }
            if (avx2 && (n & 7) == 0)    { fp32_bf16_gu_rows_avx2(blob, f.gu_row, f.up_off, n, glu, act, nt, ff, r0, r1); return; }
        }
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * f.gu_row;
        const uint8_t* ur = blob + f.up_off + (size_t) r * f.up_row;
        for (int t = 0; t < nt; ++t) {
            float g = f.gu_type == GGML_TYPE_NVFP4 ? dot_nvfp4_f32_scalar(gr, n, act[t]) * sg
                    : f.gu_type == GGML_TYPE_BF16  ? dot_bf16_f32_scalar(gr, n, act[t])
                                                   : dot_fp8_b128_f32_scalar(gr, n, act[t]);
            float u = f.gu_type == GGML_TYPE_NVFP4 ? dot_nvfp4_f32_scalar(ur, n, act[t]) * su
                    : f.gu_type == GGML_TYPE_BF16  ? dot_bf16_f32_scalar(ur, n, act[t])
                                                   : dot_fp8_b128_f32_scalar(ur, n, act[t]);
            ff[t][r] = swiglu(glu, g, u);
        }
    }
}

void fp32_down_rows(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* out,
                    int r0, int r1, float sd) {
    const int n = (int) f.n_ffk;
    if constexpr (!platform::kArm64) {
        static const bool avx512 = cpu_avx512_ok();
        static const bool avx2 = cpu_avx2_ok();
        if (f.d_type == GGML_TYPE_NVFP4) {
            if (avx512) { fp32_nvfp4_down_rows_avx512(blob + f.down_off, f.d_row, n, sd, act, nt, out, r0, r1); return; }
            if (avx2)   { fp32_nvfp4_down_rows_avx2(blob + f.down_off, f.d_row, n, sd, act, nt, out, r0, r1); return; }
        } else if (f.d_type == GGML_TYPE_FP8_B128) {
            if (avx512) { fp32_fp8_b128_down_rows_avx512(blob + f.down_off, f.d_row, n, act, nt, out, r0, r1); return; }
            if (avx2)   { fp32_fp8_b128_down_rows_avx2(blob + f.down_off, f.d_row, n, act, nt, out, r0, r1); return; }
        } else if (f.d_type == GGML_TYPE_BF16) {
            if (avx512 && (n & 15) == 0) { fp32_bf16_down_rows_avx512(blob + f.down_off, f.d_row, n, act, nt, out, r0, r1); return; }
            if (avx2 && (n & 7) == 0)    { fp32_bf16_down_rows_avx2(blob + f.down_off, f.d_row, n, act, nt, out, r0, r1); return; }
        }
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
        for (int t = 0; t < nt; ++t) {
            out[t][r] = f.d_type == GGML_TYPE_NVFP4 ? dot_nvfp4_f32_scalar(dr, n, act[t]) * sd
                      : f.d_type == GGML_TYPE_BF16  ? dot_bf16_f32_scalar(dr, n, act[t])
                                                    : dot_fp8_b128_f32_scalar(dr, n, act[t]);
        }
    }
}

}  // namespace

static bool legacy_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err,
                float swiglu_limit, int up_type) {
    if (up_type < 0) up_type = gu_type;
    if (core::exl3_supported(gu_type) || core::exl3_supported(d_type)) {
#if defined(MOENGINE_PLUGIN_EXL3)
        if constexpr (platform::kArm64) {
            err = "native experts: EXL3 experts need an x86-64 build (no NEON kernels)";
            return false;
        }
        if (!core::exl3_supported(gu_type) || !core::exl3_supported(d_type) || up_type != gu_type) {
            err = "native experts: an EXL3 layer needs EXL3 gate, up and down of one gate/up type";
            return false;
        }
        if (swiglu_limit > 0.f) {   // the EXL3 gate/up kernel has the plain SwiGLU built in
            err = "native experts: the EXL3 types take no SwiGLU limit";
            return false;
        }
        if (n_embd <= 0 || n_ff <= 0) {
            err = "native experts: EXL3 expert geometry " + std::to_string(n_embd) + " x " + std::to_string(n_ff) +
                  " is empty";
            return false;
        }
        if (n_embd % kExl3Had || n_ff % kExl3Had) {
            err = "native experts: EXL3 expert geometry is not whole 128-value blocks";
            return false;
        }
        if (n_embd > kExl3MaxN || n_ff > kExl3MaxN) {
            err = "native experts: EXL3 experts take at most " + std::to_string(kExl3MaxN) + " inputs per matrix";
            return false;
        }
        f.gu_type = gu_type;
        f.up_type = gu_type;
        f.d_type = d_type;
        f.gu_act = f.d_act = kNativeActF32;
        f.n_embd = n_embd;
        f.n_ff = f.n_ffk = n_ff;
        f.swiglu_limit = 0.f;
        f.gate_softcap = f.up_softcap = 0.f;
        f.gu_row = exl3_matrix_bytes(gu_type, n_embd, 1);
        f.up_row = f.gu_row;
        f.d_row = exl3_matrix_bytes(d_type, n_ff, 1);
        f.up_off = f.gu_row * (size_t) n_ff;
        f.down_off = 2 * f.up_off;
        f.tail = exl3_vec_bytes(n_embd, n_ff);
        f.bytes = f.down_off + f.d_row * (size_t) n_embd + f.tail;
        f.act_bytes = sizeof(float) * (size_t) n_embd;
        f.h_bytes = sizeof(float) * (size_t) n_ff;
        // the activation has no fixed buffer here (n_embd <= kExl3MaxN above): callers size it by native_act_stride()
        if (f.h_bytes > kNativeHBytes) {
            err = "native experts: activation larger than the pool's buffers";
            return false;
        }
        return true;
#else
        err = "native experts: EXL3 experts need the EXL3 plugin (-DMOENGINE_PLUGINS=exl3)";
        return false;
#endif
    }
    if (gu_type == GGML_TYPE_BF16 || up_type == GGML_TYPE_BF16 || d_type == GGML_TYPE_BF16) {
        if (gu_type != GGML_TYPE_BF16 || up_type != GGML_TYPE_BF16 || d_type != GGML_TYPE_BF16) {
            err = "native experts: BF16 gate, up and down must all be BF16";
            return false;
        }
        if (n_embd <= 0 || n_ff <= 0 || (n_embd % 8) != 0 || (n_ff % 8) != 0) {
            err = "native experts: BF16 expert geometry must be positive multiples of 8";
            return false;
        }
        if (n_ff > kNativeMaxFF) {
            err = "native experts: intermediate width larger than the pool's buffers";
            return false;
        }
        f.gu_type = GGML_TYPE_BF16;
        f.up_type = GGML_TYPE_BF16;
        f.d_type = GGML_TYPE_BF16;
        f.gu_act = kNativeActF32;
        f.d_act = kNativeActF32;
        f.n_embd = n_embd;
        f.n_ff = n_ff;
        f.n_ffk = n_ff;
        f.swiglu_limit = swiglu_limit;
        f.gate_softcap = f.up_softcap = 0.f;
        f.gu_row = (size_t) n_embd * 2u;
        f.up_row = f.gu_row;
        f.d_row = (size_t) n_ff * 2u;
        f.up_off = f.gu_row * (size_t) n_ff;
        f.down_off = f.up_off + f.up_row * (size_t) n_ff;
        f.tail = 0;
        f.bytes = f.down_off + f.d_row * (size_t) n_embd;
        f.act_bytes = sizeof(float) * (size_t) n_embd;
        f.h_bytes = sizeof(float) * (size_t) n_ff;
        if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes) {
            err = "native experts: activation larger than the pool's buffers";
            return false;
        }
        return true;
    }
    const ggml_type_traits_cpu* tg = traits(gu_type);
    const ggml_type_traits_cpu* tu = traits(up_type);
    const ggml_type_traits_cpu* td = traits(d_type);
    if (tg == nullptr || tg->vec_dot == nullptr || td == nullptr || td->vec_dot == nullptr || tu == nullptr ||
        tu->vec_dot == nullptr) {
        err = "native experts: no CPU dot product for type " +
              std::to_string(!(tg && tg->vec_dot) ? gu_type : !(tu && tu->vec_dot) ? up_type : d_type);
        return false;
    }
    if (tu->vec_dot_type != tg->vec_dot_type || n_embd % ggml_blck_size((ggml_type) up_type) ||
        (up_type != gu_type && (gu_type == GGML_TYPE_NVFP4 || up_type == GGML_TYPE_NVFP4 || gu_type == GGML_TYPE_Q2_0 ||
                               up_type == GGML_TYPE_Q2_0))) {
        // NVFP4's scale tail and the Q2_0 kernels' own activations are whole-layer
        err = "native experts: gate type " + std::to_string(gu_type) + " and up type " + std::to_string(up_type) +
              " cannot share one layer";
        return false;
    }
    const ggml_type_traits_cpu* ag = traits(tg->vec_dot_type);
    const ggml_type_traits_cpu* ad = traits(td->vec_dot_type);
    if (ag == nullptr || ag->from_float == nullptr || ad == nullptr || ad->from_float == nullptr) {
        err = "native experts: cannot quantize an activation for this layer";
        return false;
    }
    if (n_embd <= 0 || n_ff <= 0) {
        err = "native experts: invalid expert geometry";
        return false;
    }
    if (n_ff > kNativeMaxFF) {
        err = "native experts: intermediate width larger than the pool's buffers";
        return false;
    }
    if ((gu_type == GGML_TYPE_Q2_0 && n_embd > kActMaxWidth) || (d_type == GGML_TYPE_Q2_0 && n_ff > kActMaxWidth)) {
        err = "native experts: Q2_0 row width larger than the pool's buffers";
        return false;
    }
    // an MXFP8 down reads whole 128-value blocks: its rows end in zero columns past n_ff
    const int64_t n_ffk = (d_type == GGML_TYPE_MXFP8 || d_type == GGML_TYPE_FP8_B128) ? (n_ff + 127) / 128 * 128 : n_ff;
    if (n_embd % ggml_blck_size((ggml_type) gu_type) || n_ffk % ggml_blck_size((ggml_type) d_type) ||
        n_embd % ggml_blck_size(tg->vec_dot_type) || n_ffk % ggml_blck_size(td->vec_dot_type)) {
        err = "native experts: expert geometry is not whole blocks";
        return false;
    }
    f.gu_type = gu_type;
    f.d_type = d_type;
    f.gu_act = (int) tg->vec_dot_type;
    f.d_act = (int) td->vec_dot_type;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.n_ffk = n_ffk;
    f.swiglu_limit = swiglu_limit;
    f.gate_softcap = f.up_softcap = 0.f;
    f.up_type = up_type;
    f.gu_row = ggml_row_size((ggml_type) gu_type, n_embd);
    f.up_row = ggml_row_size((ggml_type) up_type, n_embd);
    f.d_row = ggml_row_size((ggml_type) d_type, n_ffk);
    f.up_off = f.gu_row * (size_t) n_ff;
    f.down_off = f.up_off + f.up_row * (size_t) n_ff;
    f.bytes = f.down_off + f.d_row * (size_t) n_embd;
    // NVFP4 keeps its per-expert FP32 scales in a tail after down, so they move with the blob through every tier.
    // The scales cover all three projections: the two kinds cannot mix in one expert.
    if ((gu_type == GGML_TYPE_NVFP4) != (d_type == GGML_TYPE_NVFP4)) {
        err = "native experts: NVFP4 gate/up and down come together (the scale tail covers all three)";
        return false;
    }
    f.tail = gu_type == GGML_TYPE_NVFP4 ? kNvfp4Tail : 0;
    f.bytes += f.tail;
    // Direct FP32 activations for NVFP4 (40) and FP8_B128 (47): eliminates silent INT8 q8_0/q8_1 activation quant (#264).
    const bool fp32_act = (gu_type == GGML_TYPE_NVFP4 && up_type == GGML_TYPE_NVFP4 && d_type == GGML_TYPE_NVFP4) ||
                          (gu_type == GGML_TYPE_FP8_B128 && up_type == GGML_TYPE_FP8_B128 && d_type == GGML_TYPE_FP8_B128);
    if (fp32_act) {
        f.gu_act = kNativeActF32;
        f.d_act = kNativeActF32;
        f.act_bytes = sizeof(float) * (size_t) n_embd;
        f.h_bytes = sizeof(float) * (size_t) n_ffk;
    } else {
        f.act_bytes = ggml_row_size(tg->vec_dot_type, n_embd);
        f.h_bytes = ggml_row_size(td->vec_dot_type, n_ffk);
    }
    if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes) {
        err = "native experts: activation larger than the pool's buffers";
        return false;
    }
    return true;
}


namespace {

void quantize_act(int act_type, const float* x, void* dst, int64_t n) {
    if constexpr (platform::kArm64) {   // every activation format through the NEON build's quantizer
        traits(act_type)->from_float(x, dst, n);
        return;
    }
    static const bool avx512 = cpu_avx512_ok();
    if (act_type == GGML_TYPE_Q8_K) {   // ggml's reference quantizer is scalar
        if (avx512) {
            quantize_q8_K_avx512(x, dst, n);
            return;
        }
        quantize_q8_K_avx2(x, dst, n);   // the engine runs on AVX2 CPUs at least
        return;
    }
    traits(act_type)->from_float(x, dst, n);
}

}  // namespace

static void legacy_quant_act(int act_type, const float* x, void* dst, int64_t n) { quantize_act(act_type, x, dst, n); }

static void legacy_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1) {
#if defined(MOENGINE_PLUGIN_EXL3)
    if (exl3_supported(f.gu_type)) {
        // no loader sets a softcap or limit on an EXL3 layer; the kernels have none, so this guards a caller bug
        if (f.gate_softcap > 0.f || f.up_softcap > 0.f || f.swiglu_limit > 0.f || f.gelu) {
            moengine::log::error("moengine", "native_gu_rows: the EXL3 types take no GELU gate, SwiGLU softcap or limit");
            throw std::runtime_error("native_gu_rows: the EXL3 types take no GELU gate, SwiGLU softcap or limit");
        }
        exl3_gu_rows(exl3_isa(), f, blob, (const float* const*) act, nt, ff, r0, r1);
        return;
    }
#endif
    if (f.gu_act == kNativeActF32 &&
        (f.gu_type == GGML_TYPE_NVFP4 || f.gu_type == GGML_TYPE_FP8_B128 || f.gu_type == GGML_TYPE_BF16)) {
        float sg = 1.f, su = 1.f;
        if (f.tail) {
            std::memcpy(&sg, blob + f.bytes - f.tail, 4);
            std::memcpy(&su, blob + f.bytes - f.tail + 4, 4);
        }
        fp32_gu_rows(f, blob, (const float* const*) act, nt, ff, r0, r1, sg, su);
        return;
    }
    // The multi-token kernels decode the weights once for all tokens; the single-token ggml dot below serves the
    // formats without one.  A token's rows round the same alone as in a group, so greedy output does not depend on
    // the number of drafts in a window.  A format with only an AVX-2 kernel (IQ4_XS) takes it on AVX-2 CPUs
    // only: an AVX-512 CPU keeps the ggml dot for it.
    static const bool avx512 = cpu_avx512_ok();
    static const bool avx2 = cpu_avx2_ok();
    static const bool cpu512 = avx512;
    // only the NVFP4 rows below take the softcapped SwiGLU: a softcapped layer of another type takes the ggml dot
    const bool soft = f.gate_softcap > 0.f || f.up_softcap > 0.f;
    if (f.up_type != f.gu_type) {   // gate and up of two types: each half on its type's row kernel
        if (f.swiglu_limit <= 0.f && f.tail == 0 && !soft && !f.gelu) {
            if (avx512 && iq512_supported(f.gu_type) && iq512_supported(f.up_type)) {
                gu_rows_mixed(iq512_rows, f, blob, act, nt, ff, r0, r1);
                return;
            }
            if (!cpu512 && avx2 && iq256_supported(f.gu_type) && iq256_supported(f.up_type)) {
                gu_rows_mixed(iq256_rows, f, blob, act, nt, ff, r0, r1);
                return;
            }
        }
        if (!avx512 && avx2 && f.tail == 0 && nt >= 2 && f.n_embd > 0 && f.n_embd % 256 == 0 &&
            iq256_supported(f.gu_type) && iq256_supported(f.up_type)) {
            gu_rows_iq_exact_256(f, blob, act, nt, ff, r0, r1);
            return;
        }
        if (f.tail == 0 && kq256_use_type(f.gu_type, nt, avx2, avx512) &&
            kq256_use_type(f.up_type, nt, avx2, avx512)) {
            gu_rows_kq(f, blob, act, nt, ff, r0, r1);
            return;
        }
        if (!avx512 && avx2 && f.tail == 0 && nt >= 2 && iq1_256_supported(f.gu_type) &&
            iq1_256_supported(f.up_type) && iq1_256_fits((int) f.n_embd)) {
            gu_rows_iq1_256(f, blob, act, nt, ff, r0, r1);
            return;
        }
        gu_rows_ggml(f, blob, act, nt, ff, r0, r1, 1.f, 1.f);
        return;
    }
    // the multi-token kernels have the plain SwiGLU built in: limited/softcapped/GELU layers take the exact path below
    if (f.swiglu_limit <= 0.f && !soft && !f.gelu && (iq512_supported(f.gu_type) || (!cpu512 && iq256_supported(f.gu_type)))) {
        if (avx512 && iq512_supported(f.gu_type)) {
            iq512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
        if (avx2 && iq256_supported(f.gu_type)) {
            iq256_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, (int) f.n_embd, act, nt, ff, r0, r1);
            return;
        }
    }
    if (!avx512 && avx2 && f.tail == 0 && nt >= 2 && f.n_embd > 0 && f.n_embd % 256 == 0 && iq256_supported(f.gu_type)) {
        gu_rows_iq_exact_256(f, blob, act, nt, ff, r0, r1);
        return;
    }
    if (f.tail == 0 && kq256_use_type(f.gu_type, nt, avx2, avx512)) {
        gu_rows_kq(f, blob, act, nt, ff, r0, r1);
        return;
    }
    if (!avx512 && avx2 && f.tail == 0 && nt >= 2 && iq1_256_supported(f.gu_type) && iq1_256_fits((int) f.n_embd)) {
        gu_rows_iq1_256(f, blob, act, nt, ff, r0, r1);
        return;
    }
    if (f.gu_type == GGML_TYPE_MXFP8 && f.up_type == GGML_TYPE_MXFP8 && f.n_ff <= kNativeMaxFF) {
        mx8_gu_rows(f, blob, act, nt, ff, r0, r1);
        return;
    }
    const int n = (int) f.n_embd;
    float sg = 1.f, su = 1.f;
    if (f.tail) {
        std::memcpy(&sg, blob + f.bytes - f.tail, 4);
        std::memcpy(&su, blob + f.bytes - f.tail + 4, 4);
    }
    // IQ1_S on AVX-512: bitwise equal per token to the ggml dot, the SwiGLU limit included.
    if (avx512 && !soft && !f.gelu && f.gu_type == GGML_TYPE_IQ1_S && iq1s_512_fits(n)) {
        iq1s_512_gu_rows(blob, f.gu_row, f.up_off, n, sg, su, f.tail != 0, f.swiglu_limit, act, nt, ff, r0, r1);
        return;
    }
    const bool exact_gu_nt =
        nt >= 2 || f.gu_type == GGML_TYPE_IQ1_M || f.gu_type == GGML_TYPE_IQ2_XXS || f.gu_type == GGML_TYPE_IQ2_XS;
    if (avx512 && !soft && !f.gelu && iq_exact_512_supported(f.gu_type) && exact_gu_nt && iq1s_512_fits(n)) {
        iq_exact_512_gu_rows(f.gu_type, blob, f.gu_row, f.up_off, n, sg, su, f.tail != 0, f.swiglu_limit, act, nt, ff, r0, r1);
        return;
    }
    // NVFP4 on AVX-512: the multi-token kernel, bitwise equal per token to the ggml dot it replaces (the layer's SwiGLU
    // included).
    if (avx512 && f.gu_type == GGML_TYPE_NVFP4 && nvfp4_512_fits((int) f.n_embd, (int) f.n_ff)) {
        nvfp4_512_gu_rows(blob, f.gu_row, f.up_off, n, sg, su, glu_of(f), act, nt, ff, r0, r1);
        return;
    }
    // The same on AVX2 CPUs, bitwise equal per token to the AVX2 ggml dot.
    if (!avx512 && avx2 && f.gu_type == GGML_TYPE_NVFP4 && nvfp4_256_fits((int) f.n_embd, (int) f.n_ff)) {
        nvfp4_256_gu_rows(blob, f.gu_row, f.up_off, n, sg, su, glu_of(f), act, nt, ff, r0, r1);
        return;
    }
    // MXFP4 multi-token AVX2 / AVX-VNNI kernel (bitwise equal per token to ggml_vec_dot_mxfp4_q8_0, incl. SiTU-GLU).
    if (avx2 && f.gu_type == GGML_TYPE_MXFP4 && mxfp4_256_fits((int) f.n_embd, (int) f.n_ff)) {
        mxfp4_256_gu_rows(blob, f.gu_row, f.up_off, n, glu_of(f), act, nt, ff, r0, r1);
        return;
    }
    gu_rows_ggml(f, blob, act, nt, ff, r0, r1, sg, su);
}

static void legacy_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1) {
#if defined(MOENGINE_PLUGIN_EXL3)
    if (exl3_supported(f.d_type)) {
        exl3_down_rows(exl3_isa(), f, blob, (const float* const*) hq, nt, out, r0, r1);
        return;
    }
#endif
    if (f.d_act == kNativeActF32 &&
        (f.d_type == GGML_TYPE_NVFP4 || f.d_type == GGML_TYPE_FP8_B128 || f.d_type == GGML_TYPE_BF16)) {
        float sd = 1.f;
        if (f.tail) std::memcpy(&sd, blob + f.bytes - f.tail + 8, 4);
        fp32_down_rows(f, blob, (const float* const*) hq, nt, out, r0, r1, sd);
        return;
    }
    static const bool avx512 = cpu_avx512_ok();
    static const bool avx2 = cpu_avx2_ok();
    // IQ4_NL down rows: the AVX-2 multi-token kernel decodes the nibbles once per block instead of once per token;
    // the ggml dot is single-token.
    if (avx2 && f.d_type == 20 && iq4nl256_fits((int) f.n_ff)) {   // the same rule as the gate/up rows
        iq4nl256_down_rows(blob + f.down_off, f.d_row, (int) f.n_ff, hq, nt, out, r0, r1);
        return;
    }
    if (f.d_type == GGML_TYPE_MXFP8) {
        mx8_down_rows(f, blob, hq, nt, out, r0, r1);
        return;
    }
    const int n = (int) f.n_ff;
    // Multi-token K-quant, Q5_0, Q5_1, and Q8_0 rows amortize weight loads and bit-unpacking across tokens.
    if (f.tail == 0 && kq256_use_type(f.d_type, nt, avx2, avx512)) {
        kq256_rows(f.d_type, blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
        return;
    }
    const ggml_vec_dot_t dot = traits(f.d_type)->vec_dot;
    float sd = 1.f;
    if (f.tail) std::memcpy(&sd, blob + f.bytes - f.tail + 8, 4);
    if (!avx512 && avx2 && !f.tail && nt >= 2 && iq1_256_supported(f.d_type) && iq1_256_fits(n)) {
        iq1_256_rows(f.d_type, blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
        return;
    }
    if (avx512 && f.d_type == GGML_TYPE_NVFP4 && nvfp4_512_fits((int) f.n_embd, (int) f.n_ff)) {
        nvfp4_512_down_rows(blob + f.down_off, f.d_row, n, sd, hq, nt, out, r0, r1);
        return;
    }
    if (!avx512 && avx2 && f.d_type == GGML_TYPE_NVFP4 && nvfp4_256_fits((int) f.n_embd, (int) f.n_ff)) {
        nvfp4_256_down_rows(blob + f.down_off, f.d_row, n, sd, hq, nt, out, r0, r1);
        return;
    }
    if (avx2 && f.d_type == GGML_TYPE_MXFP4 && mxfp4_256_fits((int) f.n_embd, (int) f.n_ff)) {
        mxfp4_256_down_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
        return;
    }
    if (avx512 && f.d_type == GGML_TYPE_IQ1_S && !f.tail && iq1s_512_fits(n)) {
        iq1s_512_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
        return;
    }
    // IQ1_M wins at nt == 1 (IQ1_S already took iq1s_512_rows above); the IQ2/IQ3 multi-token kernels only pay off
    // once weight decode is amortized across two or more tokens.
    if (avx512 && !f.tail && iq_exact_512_supported(f.d_type) && (f.d_type == GGML_TYPE_IQ1_M || nt >= 2) &&
        iq1s_512_fits(n)) {
        iq_exact_512_rows(f.d_type, blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
        return;
    }
    if (!avx512 && cpu_avx2_ok() && !f.tail && nt >= 2 && iq256_supported(f.d_type) && n > 0 && n % 256 == 0) {
        iq_exact_256_rows(f.d_type, blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);
        return;
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
        for (int t = 0; t < nt; ++t) {
            float s = 0.f;
            dot(n, &s, 0, dr, 0, hq[t], 0, 1);
            out[t][r] = f.tail ? s * sd : s;
        }
    }
}


static void legacy_q2_rows(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                           int r0, int r1) {
    if constexpr (platform::kArm64) {
        q2_0_gguf_rows_multi_neon(w, row_bytes, nblocks, a, nt, out, r0, r1);
        return;
    }
    if (cpu_avx512_ok()) q2_0_gguf_rows_multi(w, row_bytes, nblocks, a, nt, out, r0, r1);
    else q2_0_gguf_rows_multi_avx2(w, row_bytes, nblocks, a, nt, out, r0, r1);
}

static void legacy_act_quant(const float* x, int n, ActQ& a) {
    if constexpr (platform::kArm64) {
        act_quant_q8_1_neon(x, n, a);
        return;
    }
    if (cpu_avx512_ok()) act_quant_q8_1(x, n, a);
    else act_quant_q8_1_avx2(x, n, a);
}

static bool legacy_exl3_gu_raw(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt,
                               float* const* gp, float* const* up, int r0, int r1) {
#if defined(MOENGINE_PLUGIN_EXL3)
    if (exl3_supported(f.gu_type)) {
        exl3_gu_rows_raw(exl3_isa(), f, blob, act, nt, gp, up, r0, r1);
        return true;
    }
#else
    (void) f; (void) blob; (void) act; (void) nt; (void) gp; (void) up; (void) r0; (void) r1;
#endif
    return false;
}

static bool legacy_exl3_finish(const NativeFmt& f, const uint8_t* blob, int nt, float* const* gp, float* const* up,
                               float* const* out) {
#if defined(MOENGINE_PLUGIN_EXL3)
    if (exl3_supported(f.gu_type)) {
        exl3_gu_finish_swiglu(exl3_isa(), f, blob, nt, gp, up, out);
        return true;
    }
#else
    (void) f; (void) blob; (void) nt; (void) gp; (void) up; (void) out;
#endif
    return false;
}

void install_legacy_cpu_hooks() noexcept {
    LegacyCpuHooks h{};
    h.fmt = &legacy_fmt;
    h.quant_act = &legacy_quant_act;
    h.gu_rows = &legacy_gu_rows;
    h.down_rows = &legacy_down_rows;
    h.q2_rows = &legacy_q2_rows;
    h.act_quant = &legacy_act_quant;
    h.exl3_gu_raw = &legacy_exl3_gu_raw;
    h.exl3_finish = &legacy_exl3_finish;
    register_legacy_cpu_hooks(h);
}

}  // namespace moengine::kernels::cpu
