// src/kernels/cpu/native_expert.cpp - native Core CPU expert row kernels (BF16, NVFP4, MXFP8, FP8_B128)
// using direct FP32 activations (zero GGML/q8_0/q8_1 dependencies in Core builds).
// Legacy GGUF/IQ/K-quant/Q2/EXL3 formats are serviced through optional runtime LegacyCpuHooks registered by
// kernels_cpu_ggml when plugins or legacy tests are linked.
#include "moengine/kernels/cpu/native_expert.hpp"
#include "moengine/kernels/cpu/expert_layout.hpp"
#include "moengine/kernels/cpu/fp32_act_cpu.hpp"
#include "moengine/kernels/cpu/legacy_cpu_hooks.hpp"
#include "moengine/kernels/cpu/swiglu.hpp"
#include "moengine/log.hpp"
#include "moengine/platform/compiler.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <cstring>
#include <vector>

namespace moengine::kernels::cpu {
namespace {

constexpr int kTypeBf16 = 30;
constexpr int kTypeNvfp4 = 40;
constexpr int kTypeMxfp8 = 46;
constexpr int kTypeFp8B128 = 47;

std::atomic<bool> g_legacy_registered{false};
LegacyCpuHooks g_legacy_hooks{};

SwiGlu glu_of(const NativeFmt& f) { return {f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu}; }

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

inline float ue8m0_to_f32_scalar(uint8_t e) noexcept {
    if (e == 0xFFu) return 0.0f;
    if (e == 0u) return std::ldexp(1.0f, -127);
    const uint32_t bits = (uint32_t) e << 23;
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

inline float dot_mxfp8_f32_scalar(const uint8_t* row, int n, const float* x) noexcept {
    const float* lut = e4m3_lut_scalar();
    const int nb = n / 128;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * 132;
        const uint8_t* qs = blk + 4;
        for (int sb = 0; sb < 4; ++sb) {
            const float d = ue8m0_to_f32_scalar(blk[sb]);
            const uint8_t* q = qs + sb * 32;
            const float* xp = x + b * 128 + sb * 32;
            float s = 0.0f;
            for (int j = 0; j < 32; ++j) s += lut[q[j]] * xp[j];
            sum += s * d;
        }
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
        if (f.gu_type == kTypeNvfp4) {
            if (avx512) { fp32_nvfp4_gu_rows_avx512(blob, f.gu_row, f.up_off, n, sg, su, glu, act, nt, ff, r0, r1); return; }
            if (avx2)   { fp32_nvfp4_gu_rows_avx2(blob, f.gu_row, f.up_off, n, sg, su, glu, act, nt, ff, r0, r1); return; }
        } else if (f.gu_type == kTypeFp8B128) {
            if (avx512) { fp32_fp8_b128_gu_rows_avx512(blob, f.gu_row, f.up_off, n, glu, act, nt, ff, r0, r1); return; }
            if (avx2)   { fp32_fp8_b128_gu_rows_avx2(blob, f.gu_row, f.up_off, n, glu, act, nt, ff, r0, r1); return; }
        } else if (f.gu_type == kTypeMxfp8) {
            if (avx512) { fp32_mxfp8_gu_rows_avx512(blob, f.gu_row, f.up_off, n, glu, act, nt, ff, r0, r1); return; }
            if (avx2)   { fp32_mxfp8_gu_rows_avx2(blob, f.gu_row, f.up_off, n, glu, act, nt, ff, r0, r1); return; }
        } else if (f.gu_type == kTypeBf16) {
            if (avx512 && (n & 15) == 0) { fp32_bf16_gu_rows_avx512(blob, f.gu_row, f.up_off, n, glu, act, nt, ff, r0, r1); return; }
            if (avx2 && (n & 7) == 0)    { fp32_bf16_gu_rows_avx2(blob, f.gu_row, f.up_off, n, glu, act, nt, ff, r0, r1); return; }
        }
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* gr = blob + (size_t) r * f.gu_row;
        const uint8_t* ur = blob + f.up_off + (size_t) r * f.up_row;
        for (int t = 0; t < nt; ++t) {
            float g = f.gu_type == kTypeNvfp4 ? dot_nvfp4_f32_scalar(gr, n, act[t]) * sg
                    : f.gu_type == kTypeBf16  ? dot_bf16_f32_scalar(gr, n, act[t])
                    : f.gu_type == kTypeMxfp8 ? dot_mxfp8_f32_scalar(gr, n, act[t])
                                              : dot_fp8_b128_f32_scalar(gr, n, act[t]);
            float u = f.gu_type == kTypeNvfp4 ? dot_nvfp4_f32_scalar(ur, n, act[t]) * su
                    : f.gu_type == kTypeBf16  ? dot_bf16_f32_scalar(ur, n, act[t])
                    : f.gu_type == kTypeMxfp8 ? dot_mxfp8_f32_scalar(ur, n, act[t])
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
        if (f.d_type == kTypeNvfp4) {
            if (avx512) { fp32_nvfp4_down_rows_avx512(blob + f.down_off, f.d_row, n, sd, act, nt, out, r0, r1); return; }
            if (avx2)   { fp32_nvfp4_down_rows_avx2(blob + f.down_off, f.d_row, n, sd, act, nt, out, r0, r1); return; }
        } else if (f.d_type == kTypeFp8B128) {
            if (avx512) { fp32_fp8_b128_down_rows_avx512(blob + f.down_off, f.d_row, n, act, nt, out, r0, r1); return; }
            if (avx2)   { fp32_fp8_b128_down_rows_avx2(blob + f.down_off, f.d_row, n, act, nt, out, r0, r1); return; }
        } else if (f.d_type == kTypeMxfp8) {
            if (avx512) { fp32_mxfp8_down_rows_avx512(blob + f.down_off, f.d_row, n, act, nt, out, r0, r1); return; }
            if (avx2)   { fp32_mxfp8_down_rows_avx2(blob + f.down_off, f.d_row, n, act, nt, out, r0, r1); return; }
        } else if (f.d_type == kTypeBf16) {
            if (avx512 && (n & 15) == 0) { fp32_bf16_down_rows_avx512(blob + f.down_off, f.d_row, n, act, nt, out, r0, r1); return; }
            if (avx2 && (n & 7) == 0)    { fp32_bf16_down_rows_avx2(blob + f.down_off, f.d_row, n, act, nt, out, r0, r1); return; }
        }
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* dr = blob + f.down_off + (size_t) r * f.d_row;
        for (int t = 0; t < nt; ++t) {
            out[t][r] = f.d_type == kTypeNvfp4 ? dot_nvfp4_f32_scalar(dr, n, act[t]) * sd
                      : f.d_type == kTypeBf16  ? dot_bf16_f32_scalar(dr, n, act[t])
                      : f.d_type == kTypeMxfp8 ? dot_mxfp8_f32_scalar(dr, n, act[t])
                                               : dot_fp8_b128_f32_scalar(dr, n, act[t]);
        }
    }
}

bool is_native_fp32_uniform(int gu_type, int up_type, int d_type) noexcept {
    if (gu_type != up_type || gu_type != d_type) return false;
    return gu_type == kTypeBf16 || gu_type == kTypeNvfp4 || gu_type == kTypeMxfp8 || gu_type == kTypeFp8B128;
}

}  // namespace

void register_legacy_cpu_hooks(const LegacyCpuHooks& hooks) noexcept {
    g_legacy_hooks = hooks;
    g_legacy_registered.store(true, std::memory_order_release);
}

const LegacyCpuHooks* legacy_cpu_hooks() noexcept {
    return g_legacy_registered.load(std::memory_order_acquire) ? &g_legacy_hooks : nullptr;
}

bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err,
                float swiglu_limit, int up_type) {
    if (up_type < 0) up_type = gu_type;
    if (is_native_fp32_uniform(gu_type, up_type, d_type)) {
        if (n_embd <= 0 || n_ff <= 0) {
            err = "native experts: invalid expert geometry";
            return false;
        }
        if (n_ff > kNativeMaxFF) {
            err = "native experts: intermediate width larger than the pool's buffers";
            return false;
        }
        const int64_t n_ffk = (d_type == kTypeMxfp8 || d_type == kTypeFp8B128) ? (n_ff + 127) / 128 * 128 : n_ff;
        if (gu_type == kTypeBf16 && ((n_embd % 8) != 0 || (n_ff % 8) != 0)) {
            err = "native experts: BF16 expert geometry must be positive multiples of 8";
            return false;
        }
        if (gu_type == kTypeNvfp4 && ((n_embd % 64) != 0 || (n_ff % 64) != 0)) {
            err = "native experts: NVFP4 expert geometry must be multiples of 64";
            return false;
        }
        if ((gu_type == kTypeMxfp8 || gu_type == kTypeFp8B128) && ((n_embd % 128) != 0 || (n_ffk % 128) != 0)) {
            err = "native experts: FP8/MXFP8 expert geometry must be multiples of 128";
            return false;
        }
        f.gu_type = gu_type;
        f.up_type = up_type;
        f.d_type = d_type;
        f.gu_act = kNativeActF32;
        f.d_act = kNativeActF32;
        f.n_embd = n_embd;
        f.n_ff = n_ff;
        f.n_ffk = n_ffk;
        f.swiglu_limit = swiglu_limit;
        f.gate_softcap = f.up_softcap = 0.f;
        if (gu_type == kTypeBf16) {
            f.gu_row = (size_t) n_embd * 2u;
            f.d_row = (size_t) n_ffk * 2u;
        } else if (gu_type == kTypeNvfp4) {
            f.gu_row = (size_t) (n_embd / 64) * 36u;
            f.d_row = (size_t) (n_ffk / 64) * 36u;
        } else {
            f.gu_row = (size_t) (n_embd / 128) * 132u;
            f.d_row = (size_t) (n_ffk / 128) * 132u;
        }
        f.up_row = f.gu_row;
        f.up_off = f.gu_row * (size_t) n_ff;
        f.down_off = f.up_off + f.up_row * (size_t) n_ff;
        f.tail = gu_type == kTypeNvfp4 ? kNvfp4Tail : 0;
        f.bytes = f.down_off + f.d_row * (size_t) n_embd + f.tail;
        f.act_bytes = sizeof(float) * (size_t) n_embd;
        f.h_bytes = sizeof(float) * (size_t) n_ffk;
        if (f.act_bytes > kNativeActBytes || f.h_bytes > kNativeHBytes) {
            err = "native experts: activation larger than the pool's buffers";
            return false;
        }
        return true;
    }
    if (const LegacyCpuHooks* h = legacy_cpu_hooks(); h != nullptr && h->fmt != nullptr) {
        return h->fmt(gu_type, d_type, n_embd, n_ff, f, err, swiglu_limit, up_type);
    }
    err = "native experts: legacy quantized type (" + std::to_string(gu_type) + "/" + std::to_string(up_type) + "/" +
          std::to_string(d_type) + ") requires MOENGINE_PLUGINS=gguf/basalt/exl3";
    return false;
}

size_t native_act_stride() {
    size_t n = kNativeActBytes;
    for (const NativeFmt& f : expert_layout().fmt) n = std::max(n, f.act_bytes);
    return (n + 63) / 64 * 64;
}

void native_quant_act(const NativeFmt& f, const float* x, void* dst) {
    if (f.gu_act == kNativeActF32) {
        std::memcpy(dst, x, f.act_bytes);
        return;
    }
    if (const LegacyCpuHooks* h = legacy_cpu_hooks(); h != nullptr && h->quant_act != nullptr) {
        h->quant_act(f.gu_act, x, dst, f.n_embd);
        return;
    }
    throw std::runtime_error("legacy quantized CPU kernel requires MOENGINE_PLUGINS=gguf/basalt/exl3");
}

void native_quant_h(const NativeFmt& f, const float* h, void* dst) {
    if (f.d_act == kNativeActF32) {
        const size_t live = sizeof(float) * (size_t) f.n_ff;
        std::memcpy(dst, h, live);
        if (f.h_bytes > live) std::memset(static_cast<uint8_t*>(dst) + live, 0, f.h_bytes - live);
        return;
    }
    if (const LegacyCpuHooks* hk = legacy_cpu_hooks(); hk != nullptr && hk->quant_act != nullptr) {
        if (f.n_ffk > f.n_ff) {
            thread_local std::vector<float> buf;
            buf.assign((size_t) f.n_ffk, 0.f);
            std::memcpy(buf.data(), h, (size_t) f.n_ff * sizeof(float));
            hk->quant_act(f.d_act, buf.data(), dst, f.n_ffk);
            return;
        }
        hk->quant_act(f.d_act, h, dst, f.n_ff);
        return;
    }
    throw std::runtime_error("legacy quantized CPU kernel requires MOENGINE_PLUGINS=gguf/basalt/exl3");
}

void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1) {
    if (f.gu_act == kNativeActF32 && is_native_fp32_uniform(f.gu_type, f.up_type, f.d_type)) {
        float sg = 1.f, su = 1.f;
        if (f.tail) {
            std::memcpy(&sg, blob + f.bytes - f.tail, 4);
            std::memcpy(&su, blob + f.bytes - f.tail + 4, 4);
        }
        fp32_gu_rows(f, blob, (const float* const*) act, nt, ff, r0, r1, sg, su);
        return;
    }
    if (const LegacyCpuHooks* h = legacy_cpu_hooks(); h != nullptr && h->gu_rows != nullptr) {
        h->gu_rows(f, blob, act, nt, ff, r0, r1);
        return;
    }
    throw std::runtime_error("legacy quantized CPU kernel requires MOENGINE_PLUGINS=gguf/basalt/exl3");
}

void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1) {
    if (f.d_act == kNativeActF32 && is_native_fp32_uniform(f.gu_type, f.up_type, f.d_type)) {
        float sd = 1.f;
        if (f.tail) std::memcpy(&sd, blob + f.bytes - f.tail + 8, 4);
        fp32_down_rows(f, blob, (const float* const*) hq, nt, out, r0, r1, sd);
        return;
    }
    if (const LegacyCpuHooks* h = legacy_cpu_hooks(); h != nullptr && h->down_rows != nullptr) {
        h->down_rows(f, blob, hq, nt, out, r0, r1);
        return;
    }
    throw std::runtime_error("legacy quantized CPU kernel requires MOENGINE_PLUGINS=gguf/basalt/exl3");
}

}  // namespace moengine::kernels::cpu
