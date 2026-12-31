// tests/kernels/cpu/fp32_act_avx512_parity.cpp - AVX-512 FP32-activation expert kernels:
// bitwise frozen-output hashes of the reference kernels, a double-precision dequantize-and-accumulate
// reference at the real Inkling 2 Mini geometry, width invariance for token counts 1..9 and split row ranges.
#include "moengine/kernels/cpu/expert_layout.hpp"
#include "moengine/kernels/cpu/fp32_act_cpu.hpp"
#include "moengine/kernels/cpu/native_expert.hpp"
#include "moengine/kernels/cpu/swiglu.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace cpu = moengine::kernels::cpu;

namespace {

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint32_t u32() { return static_cast<uint32_t>(next() >> 32); }
    float act() { return (static_cast<float>(u32() >> 8) * (1.0f / 16777216.0f) - 0.5f) * 6.0f; }
};

uint64_t fnv1a_floats(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ULL;
    for (float x : v) {
        uint32_t b;
        std::memcpy(&b, &x, 4);
        for (int i = 0; i < 4; ++i) {
            h ^= (b >> (8 * i)) & 0xFFu;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

double e4m3_value(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    double v;
    if (e == 15 && m == 7) v = 0.0;
    else if (e == 0) v = std::ldexp(static_cast<double>(m), -9);
    else v = std::ldexp(1.0 + m / 8.0, e - 7);
    return (c & 0x80) ? -v : v;
}

double ue8m0_value(uint8_t e) {
    if (e == 255) return 0.0;
    return std::ldexp(1.0, e == 0 ? -127 : static_cast<int>(e) - 127);
}

float bf16_value(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

constexpr int kH = 2304, kF = 1152, kMT = 9;

struct Case {
    const char* name;
    int type;
    uint64_t gu_hash = 0, down_hash = 0;
};

void put_nvfp4_block(uint8_t* dst, SplitMix64& rng) {
    for (int k = 0; k < 4; ++k) dst[k] = static_cast<uint8_t>(0x28 + (rng.u32() & 0x3f));
    for (int i = 4; i < 36; ++i) dst[i] = static_cast<uint8_t>(rng.u32());
}

void fill_weights(int type, std::vector<uint8_t>& blob, const cpu::NativeFmt& f, SplitMix64& rng) {
    for (uint8_t& b : blob) b = static_cast<uint8_t>(rng.u32());
    if (type == 40) {
        const size_t weight_bytes = blob.size() - f.tail;
        for (size_t off = 0; off < weight_bytes; off += 36) put_nvfp4_block(blob.data() + off, rng);
        const float tail[4] = {0.75f, 1.25f, 0.5f, 0.f};
        std::memcpy(blob.data() + f.bytes - f.tail, tail, sizeof tail);
    } else if (type == 46) {
        static const uint8_t special[] = {0x00, 0x01, 0x07, 0x08, 0x7e, 0x7f, 0x80, 0x81, 0xfe, 0xff};
        for (size_t off = 0; off + 132 <= blob.size(); off += 132) {
            uint8_t* b = blob.data() + off;
            for (int k = 0; k < 4; ++k) b[k] = static_cast<uint8_t>(112 + (rng.u32() % 14));
            for (int i = 4; i < 132; ++i) b[i] = (rng.u32() % 8 == 0) ? special[rng.u32() % 10] : static_cast<uint8_t>(rng.u32());
        }
    } else if (type == 47) {
        for (size_t off = 0; off + 132 <= blob.size(); off += 132) {
            uint8_t* b = blob.data() + off;
            const uint32_t bits = 0x3a800000u | (rng.u32() & 0x007fffffu);
            std::memcpy(b, &bits, 4);
            for (int i = 4; i < 132; ++i) b[i] = static_cast<uint8_t>(rng.u32());
        }
    } else {
        for (size_t i = 0; i + 2 <= blob.size(); i += 2) {
            const uint16_t h = static_cast<uint16_t>((rng.u32() % 2 ? 0x8000 : 0) | (112 + rng.u32() % 28) << 7 |
                                                      (rng.u32() & 0x7f));
            std::memcpy(blob.data() + i, &h, 2);
        }
    }
}

void dequant_row(int type, const uint8_t* blob, int64_t row, int64_t ncols, double* out,
                 int64_t out_stride) {
    if (type == 40) {
        const uint8_t* rowp = blob + static_cast<size_t>(row) * static_cast<size_t>((ncols / 64) * 36);
        for (int64_t b = 0; b < ncols / 64; ++b) {
            const uint8_t* blk = rowp + static_cast<size_t>(b) * 36;
            for (int sb = 0; sb < 4; ++sb) {
                const double ws = e4m3_value(blk[sb]);
                for (int j = 0; j < 8; ++j) {
                    const uint8_t q = blk[4 + sb * 8 + j];
                    static const double e2m1[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
                    const int lo = q & 15, hi = q >> 4;
                    const double vlo = (lo & 8 ? -1 : 1) * e2m1[lo & 7] * ws;
                    const double vhi = (hi & 8 ? -1 : 1) * e2m1[hi & 7] * ws;
                    out[static_cast<int64_t>(b * 64 + sb * 16 + j) * out_stride] = vlo;
                    out[static_cast<int64_t>(b * 64 + sb * 16 + 8 + j) * out_stride] = vhi;
                }
            }
        }
    } else if (type == 46 || type == 47) {
        const size_t row_bytes = static_cast<size_t>(ncols / 128) * 132;
        const uint8_t* rowp = blob + static_cast<size_t>(row) * row_bytes;
        for (int64_t b = 0; b < ncols / 128; ++b) {
            const uint8_t* blk = rowp + static_cast<size_t>(b) * 132;
            for (int sb = 0; sb < 4; ++sb) {
                const double ws = type == 46 ? ue8m0_value(blk[sb]) : [&] {
                    float d;
                    std::memcpy(&d, blk, 4);
                    return static_cast<double>(d);
                }();
                for (int j = 0; j < 32; ++j)
                    out[static_cast<int64_t>(b * 128 + sb * 32 + j) * out_stride] =
                        e4m3_value(blk[4 + sb * 32 + j]) * ws;
            }
        }
    } else {
        const uint16_t* rowp = reinterpret_cast<const uint16_t*>(blob) + static_cast<size_t>(row) * ncols;
        for (int64_t c = 0; c < ncols; ++c) out[c * out_stride] = bf16_value(rowp[c]);
    }
}

int run_case(Case& c, bool print_hashes) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(c.type, c.type, kH, kF, f, err)) {
        std::printf("%s: native_fmt failed: %s\n", c.name, err.c_str());
        return 1;
    }
    SplitMix64 rng(0x123456789abcdef0ULL ^ static_cast<uint64_t>(c.type));
    std::vector<uint8_t> blob(static_cast<size_t>(f.bytes));
    fill_weights(c.type, blob, f, rng);
    const int64_t HK = f.n_ffk;
    std::vector<float> x(static_cast<size_t>(kMT) * kH), h(static_cast<size_t>(kMT) * HK);
    for (int t = 0; t < kMT; ++t) {
        for (int i = 0; i < kH; ++i) {
            const int32_t v = static_cast<int32_t>(rng.u32() & 0xFFFFu) - 32768;
            x[static_cast<size_t>(t) * kH + i] = std::ldexp(static_cast<float>(v), -13);
        }
        for (int i = 0; i < HK; ++i) {
            const int32_t v = static_cast<int32_t>(rng.u32() & 0xFFFFu) - 32768;
            h[static_cast<size_t>(t) * HK + i] = std::ldexp(static_cast<float>(v), -17);
        }
    }
    const float* ap[kMT];
    const float* hp[kMT];
    for (int t = 0; t < kMT; ++t) {
        ap[t] = x.data() + static_cast<size_t>(t) * kH;
        hp[t] = h.data() + static_cast<size_t>(t) * HK;
    }
    float sg = 1.f, su = 1.f, sd = 1.f;
    if (c.type == 40) std::memcpy(&sg, blob.data() + f.bytes - f.tail, 4), std::memcpy(&su, blob.data() + f.bytes - f.tail + 4, 4), std::memcpy(&sd, blob.data() + f.bytes - f.tail + 8, 4);
    const cpu::SwiGlu glu{};
    auto gu = [&](int nt, float* const* ff, int r0, int r1) {
        if (c.type == 40) cpu::fp32_nvfp4_gu_rows_avx512(blob.data(), f.gu_row, f.up_off, kH, sg, su, glu, ap, nt, ff, r0, r1);
        else if (c.type == 46) cpu::fp32_mxfp8_gu_rows_avx512(blob.data(), f.gu_row, f.up_off, kH, glu, ap, nt, ff, r0, r1);
        else if (c.type == 47) cpu::fp32_fp8_b128_gu_rows_avx512(blob.data(), f.gu_row, f.up_off, kH, glu, ap, nt, ff, r0, r1);
        else cpu::fp32_bf16_gu_rows_avx512(blob.data(), f.gu_row, f.up_off, kH, glu, ap, nt, ff, r0, r1);
    };
    auto down = [&](int nt, float* const* out, int r0, int r1) {
        if (c.type == 40) cpu::fp32_nvfp4_down_rows_avx512(blob.data() + f.down_off, f.d_row, static_cast<int>(HK), sd, hp, nt, out, r0, r1);
        else if (c.type == 46) cpu::fp32_mxfp8_down_rows_avx512(blob.data() + f.down_off, f.d_row, static_cast<int>(HK), hp, nt, out, r0, r1);
        else if (c.type == 47) cpu::fp32_fp8_b128_down_rows_avx512(blob.data() + f.down_off, f.d_row, static_cast<int>(HK), hp, nt, out, r0, r1);
        else cpu::fp32_bf16_down_rows_avx512(blob.data() + f.down_off, f.d_row, static_cast<int>(HK), hp, nt, out, r0, r1);
    };

    std::vector<float> ff(static_cast<size_t>(kMT) * kF), dn(static_cast<size_t>(kMT) * kH);
    std::vector<float*> ffp(kMT), dnp(kMT);
    for (int t = 0; t < kMT; ++t) {
        ffp[t] = ff.data() + static_cast<size_t>(t) * kF;
        dnp[t] = dn.data() + static_cast<size_t>(t) * kH;
    }
    gu(kMT, ffp.data(), 0, kF);
    down(kMT, dnp.data(), 0, kH);
    if (print_hashes) {
        std::printf("%s gu_hash=0x%016llx down_hash=0x%016llx\n", c.name,
                    static_cast<unsigned long long>(fnv1a_floats(ff)),
                    static_cast<unsigned long long>(fnv1a_floats(dn)));
    }
    int failures = 0;
    if (c.gu_hash != 0 && (fnv1a_floats(ff) != c.gu_hash || fnv1a_floats(dn) != c.down_hash)) {
        std::printf("%s: frozen hash mismatch: got 0x%016llx / 0x%016llx expected 0x%016llx / 0x%016llx\n",
                    c.name, static_cast<unsigned long long>(fnv1a_floats(ff)),
                    static_cast<unsigned long long>(fnv1a_floats(dn)),
                    static_cast<unsigned long long>(c.gu_hash), static_cast<unsigned long long>(c.down_hash));
        ++failures;
    }

    // Double-precision dequantize-and-accumulate reference at the real geometry.
    const int64_t gr = kF, dr = kH;
    std::vector<double> G(static_cast<size_t>(gr) * kH), U(static_cast<size_t>(gr) * kH), D(static_cast<size_t>(dr) * HK);
    for (int64_t r = 0; r < gr; ++r) {
        dequant_row(c.type, blob.data(), r, kH, G.data() + static_cast<size_t>(r) * kH, 1);
        dequant_row(c.type, blob.data() + f.up_off, r, kH, U.data() + static_cast<size_t>(r) * kH, 1);
    }
    for (int64_t r = 0; r < dr; ++r)
        dequant_row(c.type, blob.data() + f.down_off, r, HK, D.data() + static_cast<size_t>(r) * HK, 1);
    double gu_max = 0, gu_refmax = 0, dn_max = 0, dn_refmax = 0;
    for (int t = 0; t < kMT; ++t) {
        const float* xt = x.data() + static_cast<size_t>(t) * kH;
        const float* ht = h.data() + static_cast<size_t>(t) * HK;
        for (int64_t r = 0; r < gr; ++r) {
            double g = 0, u = 0;
            for (int64_t i = 0; i < kH; ++i) {
                const double xv = xt[i];
                g += G[static_cast<size_t>(r) * kH + i] * xv;
                u += U[static_cast<size_t>(r) * kH + i] * xv;
            }
            const double gs = g * (c.type == 40 ? sg : 1.0), us = u * (c.type == 40 ? su : 1.0);
            const double ref = (gs / (1.0 + std::exp(-gs))) * us;
            const double got = ffp[t] ? ff[static_cast<size_t>(t) * kF + r] : 0.0;
            gu_max = std::fmax(gu_max, std::fabs(got - ref));
            gu_refmax = std::fmax(gu_refmax, std::fabs(ref));
        }
        for (int64_t r = 0; r < dr; ++r) {
            double o = 0;
            for (int64_t i = 0; i < HK; ++i) o += D[static_cast<size_t>(r) * HK + i] * ht[i];
            if (c.type == 40) o *= sd;
            const double got = dn[static_cast<size_t>(t) * kH + r];
            dn_max = std::fmax(dn_max, std::fabs(got - o));
            dn_refmax = std::fmax(dn_refmax, std::fabs(o));
        }
    }
    const double gu_rel = gu_max / (gu_refmax + 1e-30), dn_rel = dn_max / (dn_refmax + 1e-30);
    const bool ref_ok = gu_rel < 1e-5 && dn_rel < 1e-5;
    std::printf("%s: double ref gate/up maxabs %.3g rel %.2e  down maxabs %.3g rel %.2e  %s\n", c.name,
                gu_max, gu_rel, dn_max, dn_rel, ref_ok ? "ok" : "FAIL");
    if (!ref_ok) ++failures;

    // Width invariance: each token matches T=1 bitwise for T=1..9, including split row ranges and the T=9 chunk boundary.
    std::vector<float> f0(static_cast<size_t>(kMT) * kF), o0(static_cast<size_t>(kMT) * kH);
    std::vector<float> f1(static_cast<size_t>(kMT) * kF), o1(static_cast<size_t>(kMT) * kH);
    for (int t = 0; t < kMT; ++t) {
        float* fp[1] = {f0.data() + static_cast<size_t>(t) * kF};
        float* op[1] = {o0.data() + static_cast<size_t>(t) * kH};
        const float* a1[1] = {ap[t]};
        const float* h1[1] = {hp[t]};
        if (c.type == 40) {
            cpu::fp32_nvfp4_gu_rows_avx512(blob.data(), f.gu_row, f.up_off, kH, sg, su, glu, a1, 1, fp, 0, kF);
            cpu::fp32_nvfp4_down_rows_avx512(blob.data() + f.down_off, f.d_row, static_cast<int>(HK), sd, h1, 1, op, 0, kH);
        } else if (c.type == 46) {
            cpu::fp32_mxfp8_gu_rows_avx512(blob.data(), f.gu_row, f.up_off, kH, glu, a1, 1, fp, 0, kF);
            cpu::fp32_mxfp8_down_rows_avx512(blob.data() + f.down_off, f.d_row, static_cast<int>(HK), h1, 1, op, 0, kH);
        } else if (c.type == 47) {
            cpu::fp32_fp8_b128_gu_rows_avx512(blob.data(), f.gu_row, f.up_off, kH, glu, a1, 1, fp, 0, kF);
            cpu::fp32_fp8_b128_down_rows_avx512(blob.data() + f.down_off, f.d_row, static_cast<int>(HK), h1, 1, op, 0, kH);
        } else {
            cpu::fp32_bf16_gu_rows_avx512(blob.data(), f.gu_row, f.up_off, kH, glu, a1, 1, fp, 0, kF);
            cpu::fp32_bf16_down_rows_avx512(blob.data() + f.down_off, f.d_row, static_cast<int>(HK), h1, 1, op, 0, kH);
        }
    }
    size_t differ = 0, total = 0;
    for (int nt = 1; nt <= kMT; ++nt) {
        std::fill(f1.begin(), f1.end(), -7.f);
        std::fill(o1.begin(), o1.end(), -7.f);
        std::vector<float*> pf(nt), po(nt);
        for (int t = 0; t < nt; ++t) {
            pf[t] = f1.data() + static_cast<size_t>(t) * kF;
            po[t] = o1.data() + static_cast<size_t>(t) * kH;
        }
        gu(nt, pf.data(), 0, kF / 2);
        gu(nt, pf.data(), kF / 2, kF);
        down(nt, po.data(), 0, kH / 2);
        down(nt, po.data(), kH / 2, kH);
        for (int t = 0; t < nt; ++t) {
            differ += std::memcmp(f0.data() + static_cast<size_t>(t) * kF, f1.data() + static_cast<size_t>(t) * kF,
                                  static_cast<size_t>(kF) * 4) != 0;
            differ += std::memcmp(o0.data() + static_cast<size_t>(t) * kH, o1.data() + static_cast<size_t>(t) * kH,
                                  static_cast<size_t>(kH) * 4) != 0;
            total += 2;
        }
    }
    std::printf("%s: width invariance x1..9 + split rows: %zu/%zu differ %s\n", c.name, differ, total,
                differ == 0 ? "ok" : "FAIL");
    if (differ != 0) ++failures;
    return failures;
}

}  // namespace

int main() {
    if (!moengine::kernels::cpu::cpu_avx512_ok()) {
        std::printf("avx512 fp32-act parity: no AVX-512 F/BW/VL/DQ/VNNI/VBMI on this CPU\n");
        return 77;
    }
    Case cases[] = {
        {"nvfp4", 40, 0x4bcdc5ade57a2d2dULL, 0xb12e6bc04e26b4ceULL},
        {"mxfp8", 46, 0xa244ff0d99b75c78ULL, 0xde8af7fb14324127ULL},
        {"fp8_b128", 47, 0x17b1c1489e669958ULL, 0x4f82a37147761544ULL},
        {"bf16", 30, 0x0700275a84546cb3ULL, 0xa646a4d0229ebbcaULL},
    };
    int failures = 0;
    for (Case& c : cases) failures += run_case(c, false);
    std::printf("avx512 fp32-act parity: %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
