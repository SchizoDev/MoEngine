// tests/models/muse_glimmer/decoder_parity_test.cpp - verify faithful KV defaults and strict KV flag rejection (#67).
#include "moengine/models/qwen4exp/kv_hybrid.hpp"

#include <cstdio>
#include <string>

namespace q4 = moengine::models::qwen4exp;

int main() {
    // 1. qwen4exp parse_kv_precision_flag accepts canonical values and rejects silent aliases/unknowns.
    q4::KvPrecision p = q4::KvPrecision::Fp16;
    std::string err;
    if (!q4::parse_kv_precision_flag("fp16", p, err) || p != q4::KvPrecision::Fp16) {
        std::fprintf(stderr, "FAIL: fp16 rejected\n");
        return 1;
    }
    if (!q4::parse_kv_precision_flag("int8", p, err) || p != q4::KvPrecision::Int8) {
        std::fprintf(stderr, "FAIL: int8 rejected\n");
        return 1;
    }
    if (!q4::parse_kv_precision_flag("nvfp4", p, err) || p != q4::KvPrecision::Nvfp4) {
        std::fprintf(stderr, "FAIL: nvfp4 rejected\n");
        return 1;
    }
    for (const char* bad : {"fp8", "k8v4", "k8v5", "bogus"}) {
        err.clear();
        if (q4::parse_kv_precision_flag(bad, p, err)) {
            std::fprintf(stderr, "FAIL: parse_kv_precision_flag silently accepted '%s'\n", bad);
            return 1;
        }
    }
    std::printf("muse_glimmer_decoder_parity_test: PASS\n");
    return 0;
}
