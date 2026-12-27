// tests/kernels/native_grouped_mxfp4_parity.cpp - MXFP4 gateless (Act::Relu2) grouped experts on the GPU.
//
// native_expert_gateless / NativeExpertLayout::relu2_cap: a blob [up rows | down rows] with no gate rows and
// h = relu(cap tanh(u / cap))^2, then the down projection.  The grouped kernels run the embedded up rows through
// the gate/up kernels as two halves of n_ff / 2 and apply relu2_q8_1_entries_kernel before the down kernels.
//
// For each shape, against a double reference over moengine::dequantize_mxfp4 rows (the validated scalar decoder):
//   768 x 4096   staged cp.async gate/up and down (the model's shape)
//   768 x 2048   staged gate/up and cp.async down
//   1024 x 2304  cp.async gate/up and cp.async down
// and the same bits across the dispatch regimes (default, plain chain without programmatic dependents, v1 and the
// per-entry old kernels), and for every entry alone versus its row in the batched call.
#include "moengine/core/fp8_bits.hpp"
#include "moengine/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace k = moengine::kernels;

namespace {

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
    ck(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T) + 256), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "cudaMemset");
    return p;
}

double rel_err(const std::vector<float>& got, const std::vector<float>& ref) {
    double n = 0.0, d = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        n += std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        d += std::fabs(static_cast<double>(ref[i]));
    }
    return n / (d + 1e-30);
}

// Fill `rows` rows of `cols` MXFP4 values with random nibbles and E8M0 exponents in 119..123 (~2^-9..2^-5).
void fill_mxfp4_rows(uint8_t* dst, int64_t rows, int64_t cols, std::mt19937& rng) {
    const int64_t nb = cols / 32;
    for (int64_t r = 0; r < rows; ++r) {
        uint8_t* row = dst + static_cast<size_t>(r) * static_cast<size_t>(nb) * 17;
        for (int64_t b = 0; b < nb; ++b) {
            uint8_t* blk = row + static_cast<size_t>(b) * 17;
            blk[0] = static_cast<uint8_t>(119 + rng() % 5);
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = static_cast<uint8_t>(rng() & 0x0f);
                const uint8_t hi = static_cast<uint8_t>(rng() & 0x0f);
                blk[1 + j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
}

void dequant_mxfp4_rows(const uint8_t* src, int64_t rows, int64_t cols, size_t row_bytes, std::vector<float>& out) {
    const int64_t nb = cols / 32;
    out.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* row = src + static_cast<size_t>(r) * row_bytes;
        for (int64_t b = 0; b < nb; ++b)
            moengine::dequantize_mxfp4(row + static_cast<size_t>(b) * 17, out.data() + static_cast<size_t>(r * cols + b * 32));
    }
}

struct Plan {
    std::vector<int> counts;        // entries per group
    std::vector<unsigned long long> ptr;
    std::vector<int32_t> start, dst, tok;
    int n_groups = 0;
    int n_tok = 0;
    int cap_groups = 0;
    int cap_entries = 0;
};

struct ShapeCase {
    const char* label;
    int64_t H = 0, FF = 0;
    float cap = 0.0f;
    k::NativeExpertLayout L;
    std::vector<std::vector<uint8_t>> blobs;   // one per group, [up rows | down rows]
    std::vector<uint8_t*> dblobs;
    std::vector<float> x;                      // n_tok * H
    float* dx = nullptr;
    uint8_t* dxq = nullptr;
    uint8_t* dscr = nullptr;
    size_t scratch_bytes = 0;
    Plan plan;

    ShapeCase(const char* label_, int64_t H_, int64_t FF_, float cap_, const std::vector<int>& counts, int cap_groups,
              int cap_entries, uint32_t seed)
        : label(label_), H(H_), FF(FF_), cap(cap_) {
        L = k::native_expert_layout(39, 39, H, FF);
        k::native_expert_gateless(L, cap);
        if (L.relu2_cap != cap || L.up_off != 0 || L.down_off != static_cast<size_t>(FF) * L.up_row ||
            L.bytes != L.down_off + static_cast<size_t>(H) * L.d_row) {
            std::printf("%s: native_expert_gateless layout is wrong (bytes %zu, down_off %zu)\n", label,
                        L.bytes, L.down_off);
            ++g_fail;
        }
        if (!k::native_expert_supported(39, 39, H, FF)) {
            std::printf("%s: MXFP4 %lld x %lld is not supported\n", label, (long long) H, (long long) FF);
            ++g_fail;
        }
        std::mt19937 rng(seed);
        const int G = static_cast<int>(counts.size());
        for (int g = 0; g < G; ++g) {
            std::vector<uint8_t> b(L.bytes, 0);
            fill_mxfp4_rows(b.data(), FF, H, rng);
            fill_mxfp4_rows(b.data() + L.down_off, H, FF, rng);
            blobs.push_back(std::move(b));
            uint8_t* db = dalloc<uint8_t>(L.bytes);
            ck(cudaMemcpy(db, blobs.back().data(), L.bytes, cudaMemcpyHostToDevice), "blob upload");
            dblobs.push_back(db);
        }
        plan.counts = counts;
        for (uint8_t* p : dblobs) plan.ptr.push_back(static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p)));
        plan.start.push_back(0);
        for (int c : counts) plan.start.push_back(plan.start.back() + c);
        const int E = plan.start.back();
        plan.n_groups = G;
        plan.n_tok = E;
        plan.cap_groups = std::max(cap_groups, G);
        plan.cap_entries = std::max(cap_entries, E);
        plan.dst.resize(static_cast<size_t>(E));
        std::iota(plan.dst.begin(), plan.dst.end(), 0);
        std::shuffle(plan.dst.begin(), plan.dst.end(), rng);
        plan.tok.resize(static_cast<size_t>(E));
        std::iota(plan.tok.begin(), plan.tok.end(), 0);
        std::shuffle(plan.tok.begin(), plan.tok.end(), rng);
        std::normal_distribution<float> xd(0.0f, 8.0f);
        x.resize(static_cast<size_t>(E) * static_cast<size_t>(H));
        for (float& v : x) v = xd(rng);
        dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "x upload");
        dxq = dalloc<uint8_t>(static_cast<size_t>(E) * static_cast<size_t>(H / 32) * 36);
        k::quantize_q8_1_rows(dx, E, H, dxq, nullptr);
        ck(cudaStreamSynchronize(nullptr), "quantize x");
        scratch_bytes = k::native_expert_scratch_bytes(plan.cap_entries, FF);
        dscr = dalloc<uint8_t>(scratch_bytes);
    }

    ~ShapeCase() {
        for (uint8_t* p : dblobs) cudaFree(p);
        cudaFree(dx);
        cudaFree(dxq);
        cudaFree(dscr);
    }
};

struct FlagGuard {
    bool old, v1, dep;
    FlagGuard(bool o, bool v, bool d)
        : old(k::iq_old_kernels()), v1(k::native_grouped_v1()), dep(k::native_grouped_set_dependents(d)) {
        k::iq_set_old_kernels(o);
        k::native_grouped_set_v1(v);
    }
    ~FlagGuard() {
        k::iq_set_old_kernels(old);
        k::native_grouped_set_v1(v1);
        k::native_grouped_set_dependents(dep);
    }
};

// One native_expert_grouped call for `plan` on `c`'s blobs.  Returns the full output buffer (cap_entries * H).
std::vector<float> gpu_run(ShapeCase& c, const Plan& plan, bool old, bool v1, bool dependents) {
    const int G = plan.n_groups, cap_g = plan.cap_groups, cap_e = plan.cap_entries;
    unsigned long long* dptr = dalloc<unsigned long long>(static_cast<size_t>(cap_g));
    int32_t* dstart = dalloc<int32_t>(static_cast<size_t>(cap_g + 1));
    int32_t* dn = dalloc<int32_t>(1);
    int32_t* ddst = dalloc<int32_t>(static_cast<size_t>(cap_e));
    int32_t* dtok = dalloc<int32_t>(static_cast<size_t>(cap_e));
    float* dout = dalloc<float>(static_cast<size_t>(cap_e) * static_cast<size_t>(c.H));
    ck(cudaMemcpy(dptr, plan.ptr.data(), plan.ptr.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "ptr");
    ck(cudaMemcpy(dstart, plan.start.data(), plan.start.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "start");
    ck(cudaMemcpy(dn, &G, sizeof(int32_t), cudaMemcpyHostToDevice), "n_groups");
    if (!plan.dst.empty()) {
        ck(cudaMemcpy(ddst, plan.dst.data(), plan.dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "dst");
        ck(cudaMemcpy(dtok, plan.tok.data(), plan.tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "tok");
    }
    ck(cudaMemset(dout, 0x5a, static_cast<size_t>(cap_e) * static_cast<size_t>(c.H) * sizeof(float)), "sentinel");
    {
        FlagGuard flags(old, v1, dependents);
        k::native_expert_grouped(c.L, dptr, dstart, dn, ddst, dtok, cap_g, cap_e, c.dxq, c.dscr, dout, nullptr);
        ck(cudaGetLastError(), "native_expert_grouped");
    }
    ck(cudaStreamSynchronize(nullptr), "sync grouped");
    std::vector<float> out(static_cast<size_t>(cap_e) * static_cast<size_t>(c.H));
    ck(cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "download out");
    cudaFree(dptr);
    cudaFree(dstart);
    cudaFree(dn);
    cudaFree(ddst);
    cudaFree(dtok);
    cudaFree(dout);
    return out;
}

// Double reference over the dequantized [up | down] rows, raw x and h = relu(cap tanh(u / cap))^2.
std::vector<float> reference_output(const ShapeCase& c, const Plan& plan) {
    const size_t H = static_cast<size_t>(c.H), FF = static_cast<size_t>(c.FF);
    const int E = plan.start.back();
    std::vector<float> ref(static_cast<size_t>(plan.cap_entries) * H, 0.0f);
    std::vector<float> U, D;
    int e = 0;
    for (int g = 0; g < plan.n_groups; ++g) {
        dequant_mxfp4_rows(c.blobs[static_cast<size_t>(g)].data(), c.FF, c.H, c.L.up_row, U);
        dequant_mxfp4_rows(c.blobs[static_cast<size_t>(g)].data() + c.L.down_off, c.H, c.FF, c.L.d_row, D);
        for (int k = plan.start[static_cast<size_t>(g)]; k < plan.start[static_cast<size_t>(g) + 1]; ++k, ++e) {
            const float* xv = c.x.data() + static_cast<size_t>(plan.tok[static_cast<size_t>(k)]) * H;
            std::vector<double> h(FF);
            for (size_t r = 0; r < FF; ++r) {
                const float* ur = U.data() + r * H;
                double u = 0.0;
                for (size_t i = 0; i < H; ++i) u += static_cast<double>(ur[i]) * static_cast<double>(xv[i]);
                const double v = std::max(static_cast<double>(c.cap) * std::tanh(u / c.cap), 0.0);
                h[r] = v * v;
            }
            float* out_row = ref.data() + static_cast<size_t>(plan.dst[static_cast<size_t>(k)]) * H;
            for (size_t j = 0; j < H; ++j) {
                const float* dr = D.data() + j * FF;
                double o = 0.0;
                for (size_t r = 0; r < FF; ++r) o += static_cast<double>(dr[r]) * h[r];
                out_row[j] = static_cast<float>(o);
            }
        }
    }
    return ref;
}

void check_shape(ShapeCase& c) {
    std::printf("%s (%lld x %lld, cap %.1f, %d groups, %d entries, cap %d/%d):\n", c.label, (long long) c.H,
                (long long) c.FF, c.cap, c.plan.n_groups, c.plan.start.back(), c.plan.cap_groups, c.plan.cap_entries);
    const std::vector<float> def = gpu_run(c, c.plan, false, false, true);
    const struct { const char* name; bool old, v1, dep; } regimes[] = {
        {"plain chain", false, false, false},
        {"v1 kernels", false, true, true},
        {"old kernels", true, false, true},
    };
    const bool wrote_all = [&] {
        const int E = c.plan.start.back();
        std::vector<bool> written(static_cast<size_t>(c.plan.cap_entries), false);
        for (int e = 0; e < E; ++e) written[static_cast<size_t>(c.plan.dst[static_cast<size_t>(e)])] = true;
        bool ok = true;
        for (int r = 0; r < c.plan.cap_entries; ++r) {
            if (written[static_cast<size_t>(r)]) continue;
            const uint8_t* p = reinterpret_cast<const uint8_t*>(def.data() + static_cast<size_t>(r) * static_cast<size_t>(c.H));
            for (size_t i = 0; i < static_cast<size_t>(c.H) * sizeof(float); ++i)
                if (p[i] != 0x5a) ok = false;
        }
        return ok;
    }();
    if (!wrote_all) {
        std::printf("  unwritten output rows were modified  FAIL\n");
        ++g_fail;
    }
    for (const auto& r : regimes) {
        const std::vector<float> got = gpu_run(c, c.plan, r.old, r.v1, r.dep);
        size_t diff = 0;
        for (size_t i = 0; i < def.size(); ++i) diff += std::memcmp(&def[i], &got[i], sizeof(float)) != 0;
        std::printf("  %-14s vs default: %s\n", r.name, diff == 0 ? "bitwise equal" : "FAIL");
        if (diff != 0) {
            std::printf("    %zu of %zu floats differ\n", diff, def.size());
            ++g_fail;
        }
    }
    // Double reference on the written rows, and each entry alone versus its batched row.
    const std::vector<float> ref = reference_output(c, c.plan);
    const int E = c.plan.start.back();
    std::vector<float> got_written(static_cast<size_t>(E) * static_cast<size_t>(c.H));
    std::vector<float> ref_written(static_cast<size_t>(E) * static_cast<size_t>(c.H));
    bool finite = true;
    for (int e = 0; e < E; ++e) {
        const size_t d = static_cast<size_t>(c.plan.dst[static_cast<size_t>(e)]);
        for (size_t i = 0; i < static_cast<size_t>(c.H); ++i) {
            got_written[static_cast<size_t>(e) * static_cast<size_t>(c.H) + i] = def[d * static_cast<size_t>(c.H) + i];
            ref_written[static_cast<size_t>(e) * static_cast<size_t>(c.H) + i] = ref[d * static_cast<size_t>(c.H) + i];
            finite = finite && std::isfinite(got_written[static_cast<size_t>(e) * static_cast<size_t>(c.H) + i]);
        }
    }
    const double rel = rel_err(got_written, ref_written);
    const bool ref_ok = finite && rel < 2e-2;
    std::printf("  vs double ref:   rel %.2e  %s\n", rel, ref_ok ? "ok" : "FAIL");
    if (!ref_ok) ++g_fail;

    size_t alone_diff = 0;
    int e = 0;
    for (int g = 0; g < c.plan.n_groups; ++g) {
        for (int k = c.plan.start[static_cast<size_t>(g)]; k < c.plan.start[static_cast<size_t>(g) + 1]; ++k, ++e) {
            Plan one;
            one.ptr = {c.plan.ptr[static_cast<size_t>(g)]};
            one.start = {0, 1};
            one.dst = {0};
            one.tok = {c.plan.tok[static_cast<size_t>(k)]};
            one.n_groups = 1;
            one.n_tok = 1;
            one.cap_groups = 1;
            one.cap_entries = 1;
            const std::vector<float> alone = gpu_run(c, one, false, false, true);
            const size_t d = static_cast<size_t>(c.plan.dst[static_cast<size_t>(k)]);
            alone_diff += std::memcmp(alone.data(), def.data() + d * static_cast<size_t>(c.H),
                                      static_cast<size_t>(c.H) * sizeof(float)) != 0;
        }
    }
    std::printf("  entries alone:   %s\n", alone_diff == 0 ? "bitwise equal to the batched rows" : "FAIL");
    if (alone_diff != 0) ++g_fail;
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
    // The gateless setter is a layout change only; the bits of the existing gate/up path must be untouched.
    {
        const bool before = k::native_grouped_set_dependents(false);
        const bool after = k::native_grouped_set_dependents(true);
        if (before != true || after != false) {
            std::printf("native_grouped_set_dependents save/restore is wrong  FAIL\n");
            ++g_fail;
        }
    }
    {
        ShapeCase staged("mxfp4 gateless staged/cpasync", 768, 4096, 16.0f, {1, 2, 5}, 4, 10, 0x1601u);
        check_shape(staged);
    }
    {
        ShapeCase mixed("mxfp4 gateless staged gu + cpasync down", 768, 2048, 16.0f, {3, 2, 2, 1}, 5, 10, 0x1602u);
        check_shape(mixed);
    }
    {
        ShapeCase cpasync("mxfp4 gateless cpasync gu + cpasync down", 1024, 2304, 16.0f, {3, 2, 2, 1}, 5, 10, 0x1603u);
        check_shape(cpasync);
    }
    if (g_fail != 0) {
        std::printf("NATIVE GROUPED MXFP4 PARITY: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("NATIVE GROUPED MXFP4 PARITY: ok\n");
    return 0;
}
