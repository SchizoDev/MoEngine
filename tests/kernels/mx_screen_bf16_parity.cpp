// tests/kernels/mx_screen_bf16_parity.cpp - the screened argmax of a verbatim BF16 head (mx_screen_pack_bf16 /
// mx_screen_top1_bf16) at the real width (3072):
//   1. Planted rows: the pick equals the argmax of the BF16 head's own one-token logits (bf16_gemv_split, tpr=32),
//      bit-for-bit the target dense_linear contract; the pick's log probability is finite and in (0, 1].
//   2. Tie: a row copied below the planted one; the lower row wins, as the full head's argmax does.
//   3. A head whose rows end inside a tile (4,100 rows): rows past the end never win.
//   4. Flat random activations (every tile near the best): picks that differ from the full argmax are counted.
//   mx_screen_bf16_parity [head rows] [trials]
#include "moengine/kernels/bf16_bits.hpp"
#include "moengine/kernels/bf16_gemv.hpp"
#include "moengine/kernels/elementwise.hpp"
#include "moengine/kernels/mx_screen.hpp"
#include "moengine/kernels/native_mmvq.hpp"
#include "moengine/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = moengine::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

constexpr int n_in = 3072;

struct Fixture {
    int64_t rows = 0;
    std::vector<uint16_t> head;
};

// Random BF16 head rows of small finite magnitude (|w| < 0.04), so random logits are ~1 while planted rows win.
Fixture make_head(int64_t rows, std::mt19937& rng) {
    Fixture f;
    f.rows = rows;
    f.head.resize(static_cast<size_t>(rows) * n_in);
    for (auto& w : f.head) {
        const float v = ((float) (rng() & 0xFFFFu) / 65535.0f - 0.5f) * 0.08f;
        w = k::bf16_from_f32(v);
    }
    return f;
}

void plant(Fixture& f, int64_t row, const std::vector<float>& x, float c) {
    for (int i = 0; i < n_in; ++i) f.head[(size_t) row * n_in + (size_t) i] = k::bf16_from_f32(c * x[(size_t) i]);
}

std::vector<float> make_x(std::mt19937& rng, float sigma = 1.0f) {
    std::normal_distribution<float> nd(0.f, sigma);
    std::vector<float> x((size_t) n_in);
    for (auto& v : x) v = nd(rng);
    return x;
}

struct Run {
    int64_t pick = -1;
    float logprob = 0.f;
    int64_t argmax = -1;
    float logp_max = 0.f;
    int64_t mismatches = 0;
};

struct Bufs {
    int64_t rows = 0;
    cudaStream_t st = nullptr;
    float* x = nullptr;
    uint16_t* x_bf16 = nullptr;
    uint8_t* x_q8 = nullptr;
    uint16_t* head = nullptr;
    void* screen = nullptr;
    void* scratch = nullptr;
    float* logits = nullptr;
    int32_t* pick = nullptr;
    float* lp = nullptr;
};

Bufs alloc_bufs(int64_t rows) {
    Bufs b;
    b.rows = rows;
    ck(cudaStreamCreate(&b.st), "cudaStreamCreate");
    ck(cudaMalloc(reinterpret_cast<void**>(&b.x), (size_t) n_in * sizeof(float)), "cudaMalloc x");
    ck(cudaMalloc(reinterpret_cast<void**>(&b.x_bf16), (size_t) n_in * sizeof(uint16_t)), "cudaMalloc x_bf16");
    ck(cudaMalloc(reinterpret_cast<void**>(&b.x_q8), k::native_q8_1_bytes(n_in, 1)), "cudaMalloc x_q8");
    ck(cudaMalloc(reinterpret_cast<void**>(&b.head), (size_t) rows * n_in * sizeof(uint16_t)), "cudaMalloc head");
    const size_t sb = k::mx_screen_bytes(n_in, rows);
    ck(cudaMalloc(reinterpret_cast<void**>(&b.screen), sb), "cudaMalloc screen");
    const size_t sc = k::mx_screen_scratch_bytes(rows);
    ck(cudaMalloc(reinterpret_cast<void**>(&b.scratch), sc), "cudaMalloc scratch");
    ck(cudaMalloc(reinterpret_cast<void**>(&b.logits), (size_t) rows * sizeof(float)), "cudaMalloc logits");
    ck(cudaMalloc(reinterpret_cast<void**>(&b.pick), sizeof(int32_t)), "cudaMalloc pick");
    ck(cudaMalloc(reinterpret_cast<void**>(&b.lp), sizeof(float)), "cudaMalloc lp");
    return b;
}

void free_bufs(Bufs& b) {
    if (b.st) cudaStreamDestroy(b.st);
    cudaFree(b.x);
    cudaFree(b.x_bf16);
    cudaFree(b.x_q8);
    cudaFree(b.head);
    cudaFree(b.screen);
    cudaFree(b.scratch);
    cudaFree(b.logits);
    cudaFree(b.pick);
    cudaFree(b.lp);
    b = {};
}

void upload_head(Bufs& b, const Fixture& f) {
    ck(cudaMemcpy(b.head, f.head.data(), f.head.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cmemcpy head");
    k::mx_screen_pack_bf16(b.head, n_in, b.rows, b.screen, b.st);
}

// Runs the full head logits (the target's BF16 T=1 arithmetic) and the screen on the same x, filling `r`.
void run_one(const Bufs& b, const Fixture& f, const std::vector<float>& x, Run& r) {
    ck(cudaMemcpy(b.x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cmemcpy x");
    k::f32_to_bf16_bulk(b.x, b.x_bf16, n_in, b.st);
    k::bf16_gemv_split(b.x_bf16, b.head, b.logits, n_in, f.rows, 32, b.st);
    std::vector<float> host(static_cast<size_t>(f.rows));
    ck(cudaMemcpy(host.data(), b.logits, host.size() * sizeof(float), cudaMemcpyDeviceToHost), "cmemcpy logits");
    r.argmax = 0;
    for (int64_t i = 1; i < f.rows; ++i)
        if (host[(size_t) i] > host[(size_t) r.argmax]) r.argmax = i;
    double sum = 0.0;
    for (float v : host) sum += std::exp((double) (v - host[(size_t) r.argmax]));
    r.logp_max = (float) (-std::log(sum));

    k::native_quantize_q8_1(b.x, b.x_q8, n_in, 1, b.st);
    k::mx_screen_top1_bf16(b.screen, b.head, b.x_q8, b.x, n_in, f.rows, nullptr, b.scratch, b.pick, nullptr, b.lp, b.st);
    ck(cudaStreamSynchronize(b.st), "sync screen");
    int32_t pick_host = -1;
    ck(cudaMemcpy(&pick_host, b.pick, sizeof(int32_t), cudaMemcpyDeviceToHost), "cmemcpy pick");
    r.pick = pick_host;
    ck(cudaMemcpy(&r.logprob, b.lp, sizeof(float), cudaMemcpyDeviceToHost), "cmemcpy lp");
    r.mismatches = r.pick == r.argmax ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    const int64_t rows = argc > 1 ? std::atoll(argv[1]) : 32768;
    const int trials = argc > 2 ? std::atoi(argv[2]) : 16;
    int failures = 0;
    const auto check = [&](bool ok, const char* what, long long a = 0, long long b = 0) {
        if (!ok) {
            ++failures;
            std::fprintf(stderr, "FAIL %s (%lld vs %lld)\n", what, a, b);
        } else {
            std::printf("ok   %s\n", what);
        }
    };
    std::mt19937 rng(20261221u);
    Fixture f = make_head(rows, rng);
    std::vector<float> x = make_x(rng);
    const int64_t r0 = 7, r1 = rows - 3;
    plant(f, r0, x, 0.004f);
    plant(f, r1, x, 0.0034f);
    Bufs b = alloc_bufs(rows);
    upload_head(b, f);
    Run r;
    run_one(b, f, x, r);
    std::printf("planted: screen pick=%lld argmax=%lld logprob=%.5f logp_max=%.5f\n", (long long) r.pick,
                (long long) r.argmax, (double) r.logprob, (double) r.logp_max);
    check(r.pick == r.argmax, "planted: screen pick equals the full head's argmax", r.pick, r.argmax);
    check(r.logprob <= 0.0f && std::isfinite(r.logprob), "planted: pick logprob is finite and <= 0", r.logprob);

    const auto check_f = [&](bool ok, const char* what, double a, double bb) {
        if (!ok) {
            ++failures;
            std::fprintf(stderr, "FAIL %s (%.6f vs %.6f)\n", what, a, bb);
        } else {
            std::printf("ok   %s\n", what);
        }
    };

    // FP64 CPU reference parity on the planted fixture (verifies exact argmax and finite logits).
    {
        int64_t cpu_argmax = 0;
        double cpu_max = -1e300;
        bool all_finite = true;
        for (int64_t row = 0; row < rows; ++row) {
            double acc = 0.0;
            const uint16_t* wr = f.head.data() + (size_t) row * (size_t) n_in;
            for (int i = 0; i < n_in; ++i) {
                const double xv = (double) k::f32_from_bf16(k::bf16_from_f32(x[(size_t) i]));
                const double wv = (double) k::f32_from_bf16(wr[(size_t) i]);
                acc += xv * wv;
            }
            if (!std::isfinite(acc)) all_finite = false;
            if (row == 0 || acc > cpu_max) {
                cpu_max = acc;
                cpu_argmax = row;
            }
        }
        check(all_finite && std::isfinite(cpu_max), "planted: FP64 CPU reference logits are all finite");
        check(r.pick == cpu_argmax, "planted: screen pick matches FP64 CPU reference argmax", r.pick, cpu_argmax);
    }

    // CUDA graph capture + replay parity under active PdlScope (exercises griddepcontrol ordering).
    {
        ck(cudaMemcpy(b.x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cmemcpy graph x");
        const k::PdlScope pdl(true, true);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(b.st, cudaStreamCaptureModeRelaxed), "graph begin");
        k::native_quantize_q8_1(b.x, b.x_q8, n_in, 1, b.st);
        k::mx_screen_top1_bf16(b.screen, b.head, b.x_q8, b.x, n_in, rows, nullptr, b.scratch, b.pick, nullptr, b.lp,
                               b.st);
        ck(cudaStreamEndCapture(b.st, &graph), "graph end");
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graph instantiate");
        int32_t g_pick = -1;
        float g_lp = 0.0f;
        for (int iter = 0; iter < 3; ++iter) {
            ck(cudaGraphLaunch(exec, b.st), "graph launch");
            ck(cudaMemcpyAsync(&g_pick, b.pick, sizeof(int32_t), cudaMemcpyDeviceToHost, b.st), "graph pick");
            ck(cudaMemcpyAsync(&g_lp, b.lp, sizeof(float), cudaMemcpyDeviceToHost, b.st), "graph lp");
            ck(cudaStreamSynchronize(b.st), "graph sync");
            check(g_pick == r.pick, "graph replay (PDL): pick matches eager", g_pick, r.pick);
            check_f(std::isfinite(g_lp) && std::fabs(g_lp - r.logprob) <= 1e-6f,
                    "graph replay (PDL): logprob matches eager", (double) g_lp, (double) r.logprob);
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    // Tie: row r0 copied to r1 makes r0 and r1 equal; the lower id must win.
    {
        Fixture tie = make_head(rows, rng);
        const int64_t a = std::min<int64_t>(r0, r1), bb = std::max<int64_t>(r0, r1);
        for (int i = 0; i < n_in; ++i) {
            const uint16_t w = k::bf16_from_f32(0.004f * x[(size_t) i]);
            tie.head[(size_t) a * n_in + (size_t) i] = w;
            tie.head[(size_t) bb * n_in + (size_t) i] = w;
        }
        upload_head(b, tie);
        Run t;
        run_one(b, tie, x, t);
        std::printf("tie: screen pick=%lld argmax=%lld\n", (long long) t.pick, (long long) t.argmax);
        check(t.pick == a && t.pick == t.argmax, "tie: the lower id wins", t.pick, a);
    }

    // Tail: rows ending inside a tile; the planted row is the last valid one and must win.
    {
        const int64_t tail_rows = 4100;
        Fixture tf = make_head(tail_rows, rng);
        const int64_t last = tail_rows - 1;
        for (int i = 0; i < n_in; ++i) tf.head[(size_t) last * n_in + (size_t) i] = k::bf16_from_f32(0.004f * x[(size_t) i]);
        Bufs tb = alloc_bufs(tail_rows);
        upload_head(tb, tf);
        Run t;
        run_one(tb, tf, x, t);
        std::printf("tail: screen pick=%lld argmax=%lld rows=%lld\n", (long long) t.pick, (long long) t.argmax,
                    (long long) tail_rows);
        check(t.pick == last && t.pick == t.argmax, "tail: rows past the end never win", t.pick, last);
        free_bufs(tb);
    }

    // Flat random activations: count rows where the screen's pick differs from the full argmax.
    {
        upload_head(b, f);
        int mismatch = 0;
        for (int i = 0; i < trials; ++i) {
            std::vector<float> xr = make_x(rng);
            Run t;
            run_one(b, f, xr, t);
            mismatch += (int) t.mismatches;
        }
        std::printf("flat random: %d / %d picks differ from the full argmax\n", mismatch, trials);
        check(mismatch * 10 <= trials, "flat random: screen picks agree with the full argmax at least 90%", mismatch,
              trials);
    }

    if (argc > 3 && std::string(argv[3]) == "--bench") {
        // The real draft-head geometry: 262144 x 3072 verbatim BF16. Compare the target's T=1 dense path
        // (f32_to_bf16_bulk + bf16_gemv_split warp-per-row) against the screen (q8_1 quant + mx_screen_top1_bf16).
        const int64_t vb = 262144;
        Fixture bf = make_head(vb, rng);
        Bufs bb = alloc_bufs(vb);
        upload_head(bb, bf);
        ck(cudaMemcpy(bb.x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "cmemcpy bench x");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "event");
        ck(cudaEventCreate(&e1), "event");
        const int iters = 20;
        float ms_full = 0.f, ms_screen = 0.f;
        ck(cudaEventRecord(e0, bb.st), "rec");
        for (int i = 0; i < iters; ++i) {
            k::f32_to_bf16_bulk(bb.x, bb.x_bf16, n_in, bb.st);
            k::bf16_gemv_split(bb.x_bf16, bb.head, bb.logits, n_in, vb, 32, bb.st);
        }
        ck(cudaEventRecord(e1, bb.st), "rec");
        ck(cudaEventSynchronize(e1), "sync");
        ck(cudaEventElapsedTime(&ms_full, e0, e1), "elapsed");
        ck(cudaEventRecord(e0, bb.st), "rec");
        for (int i = 0; i < iters; ++i) {
            k::native_quantize_q8_1(bb.x, bb.x_q8, n_in, 1, bb.st);
            k::mx_screen_top1_bf16(bb.screen, bb.head, bb.x_q8, bb.x, n_in, vb, nullptr, bb.scratch, bb.pick,
                                   nullptr, bb.lp, bb.st);
        }
        ck(cudaEventRecord(e1, bb.st), "rec");
        ck(cudaEventSynchronize(e1), "sync");
        ck(cudaEventElapsedTime(&ms_screen, e0, e1), "elapsed");
        std::printf("bench rows=%lld full_batch_linear=%.3f ms screen=%.3f ms speedup=%.2fx\n", (long long) vb,
                    (double) ms_full / iters, (double) ms_screen / iters,
                    ms_screen > 0.f ? (double) ms_full / (double) ms_screen : 0.0);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        free_bufs(bb);
    }

    free_bufs(b);
    std::printf("%s\n", failures ? "FAILED" : "mx_screen_bf16_parity: ok");
    return failures ? 1 : 0;
}
