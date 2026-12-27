// tests/kernels/cpu/mxfp4_mxfp8_avx2_test.cpp - the AVX2 + FMA MXFP4 x block_mxfp8 CPU expert dot against the scalar
// reference (the fallback in session.cpp) and a double reference, across token tiles (1..17) and superblock counts.
// Exits 77 on a host without AVX2.
#include "moengine/kernels/cpu/expert_layout.hpp"
#include "moengine/kernels/cpu/mxfp4_mxfp8_avx2.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = moengine::kernels::cpu;

namespace {

constexpr float kE2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                             -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

const float* e4m3_to_f32_lut() {
    static const auto lut = []() {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) {
            const float s = (i & 0x80) ? -1.0f : 1.0f;
            const int e = (i >> 3) & 0xF;
            const int m = i & 0x7;
            if (e == 0) t[static_cast<size_t>(i)] = s * std::ldexp(static_cast<float>(m), -9);
            else if (e == 15 && m == 7) t[static_cast<size_t>(i)] = 0.0f;
            else t[static_cast<size_t>(i)] = s * std::ldexp(static_cast<float>(8 + m), e - 10);
        }
        return t;
    }();
    return lut.data();
}

inline float ue8m0_to_f32(uint8_t sb) {
    uint32_t bits = (sb == 0u) ? 0x00400000u : (static_cast<uint32_t>(sb) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void scalar_ref(const uint8_t* w_base, size_t w_row_bytes, int n_in, const void* const* act_ptrs, int nt,
                float* const* out_ptrs, int r0, int nr) {
    const float* e4m3 = e4m3_to_f32_lut();
    const int nb = n_in / 32;
    for (int r = 0; r < nr; ++r) {
        const uint8_t* w_row = w_base + static_cast<size_t>(r0 + r) * w_row_bytes;
        for (int j = 0; j < nt; ++j) {
            const uint8_t* x_row = static_cast<const uint8_t*>(act_ptrs[j]);
            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* wb = w_row + static_cast<size_t>(b) * 17;
                const float sw = ue8m0_to_f32(wb[0]);
                const uint8_t* qs = wb + 1;
                const uint8_t* x_sb = x_row + static_cast<size_t>(b >> 2) * 132;
                const int sub = b & 3;
                const float sx = ue8m0_to_f32(x_sb[sub]);
                const uint8_t* xc = x_sb + 4 + static_cast<size_t>(sub) * 32;
                float s = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t byte = qs[i];
                    s += kE2M1[byte & 0x0Fu] * e4m3[xc[i]];
                    s += kE2M1[byte >> 4] * e4m3[xc[i + 16]];
                }
                acc += (sw * sx) * s;
            }
            out_ptrs[j][r] = acc;
        }
    }
}

double double_ref(int n_in, const uint8_t* w_row, const uint8_t* x_row, double* mag) {
    const float* e4m3 = e4m3_to_f32_lut();
    double acc = 0.0, m = 0.0;
    const int nb = n_in / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* wb = w_row + static_cast<size_t>(b) * 17;
        const double sw = ue8m0_to_f32(wb[0]);
        const uint8_t* qs = wb + 1;
        const uint8_t* x_sb = x_row + static_cast<size_t>(b >> 2) * 132;
        const int sub = b & 3;
        const double sx = ue8m0_to_f32(x_sb[sub]);
        const uint8_t* xc = x_sb + 4 + static_cast<size_t>(sub) * 32;
        double s = 0.0;
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = qs[i];
            const double a = kE2M1[byte & 0x0Fu] * e4m3[xc[i]];
            const double c = kE2M1[byte >> 4] * e4m3[xc[i + 16]];
            s += a + c;
            m += std::fabs(a) + std::fabs(c);
        }
        acc += (sw * sx) * s;
    }
    *mag = m;
    return acc;
}

int check_case(uint32_t seed, int n_in, int nt, int nr, int r0) {
    std::mt19937 rng(seed);
    const size_t row_bytes = static_cast<size_t>(n_in / 32) * 17;
    const int total_rows = r0 + nr;
    std::vector<uint8_t> w(static_cast<size_t>(total_rows) * row_bytes);
    for (int r = 0; r < total_rows; ++r) {
        for (int b = 0; b < n_in / 32; ++b) {
            uint8_t* blk = w.data() + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * 17;
            blk[0] = static_cast<uint8_t>(119 + rng() % 4);
            for (int j = 0; j < 16; ++j) blk[1 + j] = static_cast<uint8_t>(rng() & 0xFFu);
        }
    }
    const size_t act_row = static_cast<size_t>(n_in / 128) * 132;
    std::vector<std::vector<uint8_t>> acts(static_cast<size_t>(nt), std::vector<uint8_t>(act_row));
    for (int j = 0; j < nt; ++j) {
        for (size_t g = 0; g < act_row; g += 132) {
            for (int s = 0; s < 4; ++s) acts[static_cast<size_t>(j)][g + static_cast<size_t>(s)] = static_cast<uint8_t>(119 + rng() % 4);
            for (size_t i = 4; i < 132; ++i) acts[static_cast<size_t>(j)][g + i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
    }
    std::vector<const void*> ap(static_cast<size_t>(nt));
    std::vector<std::vector<float>> want(static_cast<size_t>(nt), std::vector<float>(static_cast<size_t>(nr)));
    std::vector<std::vector<float>> got(static_cast<size_t>(nt), std::vector<float>(static_cast<size_t>(nr)));
    std::vector<float*> wp(static_cast<size_t>(nt)), gp(static_cast<size_t>(nt));
    for (int j = 0; j < nt; ++j) {
        ap[static_cast<size_t>(j)] = acts[static_cast<size_t>(j)].data();
        wp[static_cast<size_t>(j)] = want[static_cast<size_t>(j)].data();
        gp[static_cast<size_t>(j)] = got[static_cast<size_t>(j)].data();
    }
    scalar_ref(w.data(), row_bytes, n_in, ap.data(), nt, wp.data(), r0, nr);
    cpu::mxfp4_mxfp8_rows_avx2(w.data(), row_bytes, n_in, ap.data(), nt, gp.data(), r0, nr);

    double max_abs = 0.0, rel_l1 = 0.0, mag = 0.0, ref_err = 0.0;
    int bad = 0;
    for (int j = 0; j < nt; ++j) {
        for (int r = 0; r < nr; ++r) {
            const double a = want[static_cast<size_t>(j)][static_cast<size_t>(r)];
            const double b = got[static_cast<size_t>(j)][static_cast<size_t>(r)];
            if (!std::isfinite(b)) {
                ++bad;
                continue;
            }
            max_abs = std::max(max_abs, std::fabs(a - b));
            rel_l1 += std::fabs(a - b);
            mag += std::fabs(a);
            double dmag = 0.0;
            const double d = double_ref(n_in, w.data() + static_cast<size_t>(r0 + r) * row_bytes,
                                        acts[static_cast<size_t>(j)].data(), &dmag);
            ref_err = std::max(ref_err, std::fabs(a - d) / std::max(dmag, 1.0));
        }
    }
    rel_l1 = rel_l1 / (mag > 1e-30 ? mag : 1e-30);
    const bool ok = bad == 0 && rel_l1 <= 1e-5;
    std::printf("  n_in=%d nt=%d nr=%d r0=%d: max_abs=%.3e rel_l1=%.3e scalar_vs_double=%.3e %s\n", n_in, nt, nr, r0,
                max_abs, rel_l1, ref_err, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

void bench() {
    struct Shape { const char* name; int n_in, nr, nt; };
    const Shape shapes[] = {
        {"W1-slice 768x256 nt=1", 768, 256, 1},
        {"W1-slice 768x256 nt=2", 768, 256, 2},
        {"W1-slice 768x256 nt=4", 768, 256, 4},
        {"W2-slice 4096x64 nt=1", 4096, 64, 1},
        {"W2-slice 4096x64 nt=2", 4096, 64, 2},
        {"W2-slice 4096x64 nt=4", 4096, 64, 4},
    };
    for (const auto& sh : shapes) {
        const int n_in = sh.n_in, nr = sh.nr, nt = sh.nt;
        const size_t row_bytes = static_cast<size_t>(n_in / 32) * 17;
        std::vector<uint8_t> w(static_cast<size_t>(nr) * row_bytes, 0x35);
        for (int r = 0; r < nr; ++r) w[static_cast<size_t>(r) * row_bytes] = 121;
        const size_t act_row = static_cast<size_t>(n_in / 128) * 132;
        std::vector<std::vector<uint8_t>> acts(static_cast<size_t>(nt), std::vector<uint8_t>(act_row, 0x21));
        std::vector<const void*> ap(static_cast<size_t>(nt));
        std::vector<std::vector<float>> out1(static_cast<size_t>(nt), std::vector<float>(static_cast<size_t>(nr)));
        std::vector<std::vector<float>> out2(static_cast<size_t>(nt), std::vector<float>(static_cast<size_t>(nr)));
        std::vector<float*> p1(static_cast<size_t>(nt)), p2(static_cast<size_t>(nt));
        for (int j = 0; j < nt; ++j) {
            ap[static_cast<size_t>(j)] = acts[static_cast<size_t>(j)].data();
            p1[static_cast<size_t>(j)] = out1[static_cast<size_t>(j)].data();
            p2[static_cast<size_t>(j)] = out2[static_cast<size_t>(j)].data();
        }
        const int reps = 80;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) scalar_ref(w.data(), row_bytes, n_in, ap.data(), nt, p1.data(), 0, nr);
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) cpu::mxfp4_mxfp8_rows_avx2(w.data(), row_bytes, n_in, ap.data(), nt, p2.data(), 0, nr);
        auto t2 = std::chrono::steady_clock::now();
        const double ms_scalar = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
        const double ms_avx2 = std::chrono::duration<double, std::milli>(t2 - t1).count() / reps;
        std::printf("bench %-24s scalar %.3f ms  avx2 %.3f ms  speedup %.2fx\n", sh.name, ms_scalar, ms_avx2,
                    ms_scalar / ms_avx2);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "--bench")) {
        bench();
        return 0;
    }
    if (!cpu::cpu_avx2_ok()) {
        std::printf("AVX2 is not available on this host, skipped\n");
        return 77;
    }
    int bad = 0;
    bad += check_case(0x9181u, 128, 1, 9, 0);
    bad += check_case(0x9182u, 128, 17, 7, 3);
    bad += check_case(0x9183u, 1536, 4, 33, 2);
    bad += check_case(0x9184u, 1536, 16, 17, 5);
    bad += check_case(0x9185u, 1536, 17, 5, 1);
    bad += check_case(0x9186u, 4096, 8, 13, 0);
    bad += check_case(0x9187u, 768, 1, 256, 0);     // W1 slice geometry, single token
    bad += check_case(0x9188u, 768, 2, 256, 0);     // W1 slice geometry, row-sliced decode
    bad += check_case(0x9189u, 4096, 2, 64, 0);     // W2 slice geometry, row-sliced decode
    std::printf(bad ? "MXFP4 x MXFP8 AVX2: %d FAILURES\n" : "MXFP4 x MXFP8 AVX2: ok\n", bad);
    return bad ? 1 : 0;
}
