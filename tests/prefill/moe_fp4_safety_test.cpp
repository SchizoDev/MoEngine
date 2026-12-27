// tests/prefill/moe_fp4_safety_test.cpp - verify moe_fp4 and moe_tile reject invalid shapes/kFF cleanly (no exit/abort).
#include "moengine/kernels/moe_ffn.hpp"
#include "moengine/prefill/moe_fp4.hpp"

#include <cstdio>

namespace fp4 = moengine::prefill::fp4;
namespace moe = moengine::kernels::moe;

int main() {
    // 1. run_batch with unsupported kFF must return false cleanly (not silently dispatch to 640 or std::exit).
    {
        fp4::Batch b{};
        b.n = 1;
        b.total_rows = 8;
        b.n_embd = 2048;
        b.ff = 768;  // unsupported width
        if (fp4::run_batch(b, nullptr)) {
            std::fprintf(stderr, "FAIL: run_batch accepted unsupported kFF=768\n");
            return 1;
        }
    }
    // 2. run_batch with b.n > kMaxBatch must return false cleanly.
    {
        fp4::Batch b{};
        b.n = fp4::kMaxBatch + 1;
        b.total_rows = 8;
        b.n_embd = 2048;
        b.ff = 512;
        if (fp4::run_batch(b, nullptr)) {
            std::fprintf(stderr, "FAIL: run_batch accepted b.n > kMaxBatch\n");
            return 1;
        }
    }
    // 3. run_batch with missing widths must return false cleanly.
    {
        fp4::Batch b{};
        b.n = 1;
        b.total_rows = 8;
        b.n_embd = 0;
        b.ff = 512;
        if (fp4::run_batch(b, nullptr)) {
            std::fprintf(stderr, "FAIL: run_batch accepted kN=0\n");
            return 1;
        }
    }
    // 4. run with invalid Product (token ids without swiglu) must return false cleanly.
    {
        int32_t dummy = 0;
        fp4::Product p{};
        p.n = 1;
        p.max_rows = 4;
        p.w_cols = 256;
        p.w_rows = 256;
        p.ids = &dummy;
        p.swiglu = false;
        if (fp4::run(p, nullptr)) {
            std::fprintf(stderr, "FAIL: fp4::run accepted ids without swiglu\n");
            return 1;
        }
    }
    // 5. moe::gate_up_tile and moe::down_tile with unsupported shape must return false cleanly (no std::abort).
    {
        moe::Experts e{};
        e.hidden = 1024;
        e.ff = 768;
        e.n_expert = 4;
        moe::TilePlan tp{};
        tp.pairs = 4;
        if (moe::gate_up_tile(e, tp, nullptr, nullptr, nullptr)) {
            std::fprintf(stderr, "FAIL: gate_up_tile accepted unsupported shape 1024x768\n");
            return 1;
        }
        if (moe::down_tile(e, tp, nullptr, nullptr, nullptr)) {
            std::fprintf(stderr, "FAIL: down_tile accepted unsupported shape 1024x768\n");
            return 1;
        }
    }
    std::printf("moe_fp4_safety_test: PASS\n");
    return 0;
}
