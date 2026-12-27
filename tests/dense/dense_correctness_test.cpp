// tests/dense/dense_correctness_test.cpp - unit tests for dense KV format dispatch and sliding-window caps (#65).
#include "dense/internal.hpp"

#include <cstdio>

namespace dm = moengine::dense;

int main() {
    dm::Geometry g{};
    g.n_layers = 4;
    g.n_kv = 4;
    g.head_dim = 128;
    g.kinds = {dm::Mixer::Attention, dm::Mixer::Attention, dm::Mixer::Attention, dm::Mixer::Attention};
    g.attn_window = {512, 0, 1024, 0};
    g.kv_formats = {0, 2, 1, 3};  // fp16, nvfp4, int8, k8v5

    dm::Options o{};
    o.max_context = 32768;

    // 1. Sliding-window layer_kv_cap must be window + kChunk (not max_context).
    if (dm::layer_kv_cap(g, 0, o.max_context) != 512 + dm::kChunk) {
        std::fprintf(stderr, "FAIL: layer 0 cap=%lld expected %d\n",
                     (long long) dm::layer_kv_cap(g, 0, o.max_context), 512 + dm::kChunk);
        return 1;
    }
    if (dm::layer_kv_cap(g, 1, o.max_context) != o.max_context) {
        std::fprintf(stderr, "FAIL: global layer 1 cap=%lld expected %lld\n",
                     (long long) dm::layer_kv_cap(g, 1, o.max_context), (long long) o.max_context);
        return 1;
    }
    if (dm::layer_kv_cap(g, 2, o.max_context) != 1024 + dm::kChunk) {
        std::fprintf(stderr, "FAIL: layer 2 cap=%lld expected %d\n",
                     (long long) dm::layer_kv_cap(g, 2, o.max_context), 1024 + dm::kChunk);
        return 1;
    }

    // 2. Per-layer kv_formats must override global options (which default to fp16).
    if (dm::kv_format_of(g, 0, o) != 0 || dm::kv_quantized_of(g, 0, o)) {
        std::fprintf(stderr, "FAIL: layer 0 expected fp16 unquantized\n");
        return 1;
    }
    if (dm::kv_format_of(g, 1, o) != 2 || !dm::kv_quantized_of(g, 1, o)) {
        std::fprintf(stderr, "FAIL: layer 1 expected nvfp4 quantized\n");
        return 1;
    }
    if (dm::kv_format_of(g, 2, o) != 1 || !dm::kv_quantized_of(g, 2, o)) {
        std::fprintf(stderr, "FAIL: layer 2 expected int8 quantized\n");
        return 1;
    }
    if (dm::kv_format_of(g, 3, o) != 3 || !dm::kv_quantized_of(g, 3, o)) {
        std::fprintf(stderr, "FAIL: layer 3 expected k8v5 quantized\n");
        return 1;
    }

    // 3. kv_cell_bytes must distinguish formats cleanly (fp16 > int8 > nvfp4).
    const uint64_t b_fp16 = dm::kv_cell_bytes(g, 0);
    const uint64_t b_int8 = dm::kv_cell_bytes(g, 1);
    const uint64_t b_fp4 = dm::kv_cell_bytes(g, 2);
    const uint64_t b_k8v5 = dm::kv_cell_bytes(g, 3);
    if (!(b_fp16 > b_int8 && b_int8 > b_fp4 && b_k8v5 > 0 && b_k8v5 < b_fp16)) {
        std::fprintf(stderr, "FAIL: unexpected kv_cell_bytes fp16=%llu int8=%llu fp4=%llu k8v5=%llu\n",
                     (unsigned long long) b_fp16, (unsigned long long) b_int8,
                     (unsigned long long) b_fp4, (unsigned long long) b_k8v5);
        return 1;
    }

    std::printf("dense_correctness_test: PASS\n");
    return 0;
}
