// tests/models/qwen4exp/kv_hybrid_test.cpp - `--kv-hybrid`: the spec's parser, its per-layer plan and its byte budget
#include "moengine/models/qwen4exp/kv_hybrid.hpp"

#include <cstdio>
#include <string>

using moengine::models::qwen4exp::KvHybridPolicy;
using moengine::models::qwen4exp::KvPrecision;
using moengine::models::qwen4exp::kv_hybrid_bytes_per_cell;
using moengine::models::qwen4exp::kv_hybrid_pool_bytes_for;
using moengine::models::qwen4exp::kv_hybrid_summary;
using moengine::models::qwen4exp::kv_precision_bytes_per_cell;
using moengine::models::qwen4exp::kv_precision_of_flag;
using moengine::models::qwen4exp::kv_uniform_bytes_per_cell;
using moengine::models::qwen4exp::parse_kv_hybrid;
using moengine::models::qwen4exp::parse_kv_precision_flag;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

/// Parse `spec` for a 12-attention-layer model (the real artifact: 48 layers, full attention every 4th).
static bool plan(const std::string& spec, KvHybridPolicy& p, KvPrecision base = KvPrecision::Fp16, int64_t n = 12) {
    std::string err;
    if (parse_kv_hybrid(spec, n, base, p, err)) return true;
    std::printf("        (rejected: %s)\n", err.c_str());
    return false;
}

/// A refusal: the spec must not parse, and the message must name the reason we expect.
static void refused(const std::string& spec, const std::string& why, KvPrecision base = KvPrecision::Fp16,
                    int64_t n = 12) {
    KvHybridPolicy p;
    std::string err;
    const bool ok = parse_kv_hybrid(spec, n, base, p, err);
    check(!ok && err.find(why) != std::string::npos, "refused `" + spec + "` (" + why + "): " + (ok ? "parsed" : err));
}

int main() {
    const moengine::kernels::QsaShapes s = moengine::kernels::qsa_real_shapes();   // n_head_kv 2, head_dim 256, page 4

    // ---- off is the default and changes nothing ------------------------------------------------
    {
        KvHybridPolicy p;
        check(plan("off", p) && p.off() && p.layers.empty(), "`off` holds no layer and leaves --kv alone");
        check(p.at(0, KvPrecision::Int8) == KvPrecision::Int8, "an off plan answers every layer with the fallback");
        check(kv_hybrid_summary(s, p).find("off") == 0, "an off plan's summary says off");
        check(plan("", p) && p.off(), "an empty spec is off");
    }

    // ---- auto: the first two and the last two attention layers INT8, the bulk NVFP4 -------------
    {
        KvHybridPolicy p;
        check(plan("auto", p) && p.layers.size() == 12, "`auto` resolves one format per attention layer");
        check(p.at(0) == KvPrecision::Int8 && p.at(1) == KvPrecision::Int8, "`auto`: the first two are int8");
        check(p.at(10) == KvPrecision::Int8 && p.at(11) == KvPrecision::Int8, "`auto`: the last two are int8");
        check(p.at(2) == KvPrecision::Nvfp4 && p.at(9) == KvPrecision::Nvfp4, "`auto`: the bulk is nvfp4");
        check(p.count(KvPrecision::Int8) == 4 && p.count(KvPrecision::Nvfp4) == 8, "`auto` counts 4 int8 + 8 nvfp4");
        check(p.distinct() == 2, "`auto` is a mixed plan");
        // per-cell: int8 is 1,056 B and nvfp4 576 B for 2 KV heads x 256 dims, so 4 x 1056 + 8 x 576
        check(kv_hybrid_bytes_per_cell(s, p) == 4 * 1056 + 8 * 576, "`auto` K/V footprint is 8832 B/cell");
        check(kv_uniform_bytes_per_cell(s, 12, KvPrecision::Fp16) == 24576, "fp16 everywhere is 24,576 B/cell");
        KvHybridPolicy spelled;
        check(plan("0-1,-2--1:int8;*:nvfp4", spelled) && spelled.layers == p.layers,
              "`0-1,-2--1:int8;*:nvfp4` is `auto` spelled out");
        check(plan("*:nvfp4;0-1:int8;-2--1:int8", spelled) && spelled.layers == p.layers,
              "the `*` default may stand first: it still only fills what no rule names");
        check(plan("*:int8;*:fp16", spelled) && spelled.count(KvPrecision::Fp16) == 12, "a later `*` wins the default");
    }

    // ---- an explicit spec, negative ordinals, single layers, ranges ------------------------------
    {
        KvHybridPolicy p;
        check(plan("-1:int8", p, KvPrecision::Nvfp4), "`-1:int8` parses");
        check(p.at(11) == KvPrecision::Int8 && p.at(10) == KvPrecision::Nvfp4, "`-1` is the last attention layer");
        check(plan("-3--1:fp16", p, KvPrecision::Nvfp4) && p.at(11) == KvPrecision::Fp16 &&
                  p.at(10) == KvPrecision::Fp16 && p.at(9) == KvPrecision::Fp16 && p.at(8) == KvPrecision::Nvfp4,
              "`-3--1:fp16` is the last three (9, 10, 11), counted from the end");
        check(plan("3..5:int8", p), "`3..5` is a range spelled with dots");
        check(p.at(3) == KvPrecision::Int8 && p.at(5) == KvPrecision::Int8 && p.at(6) == KvPrecision::Fp16,
              "`3..5:int8` covers exactly 3, 4 and 5");
        check(plan("*:int8", p) && p.distinct() == 1 && p.count(KvPrecision::Int8) == 12, "`*:int8` is uniform");
        check(plan(" * : NVFP4 ", p) && p.count(KvPrecision::Nvfp4) == 12, "spaces and case are not significant");
        check(plan("0:int8;0:nvfp4", p) && p.at(0) == KvPrecision::Nvfp4, "a later rule wins over an earlier one");
        check(plan("0-5:int8;3-8:fp16", p) && p.at(2) == KvPrecision::Int8 && p.at(3) == KvPrecision::Fp16 &&
                  p.at(8) == KvPrecision::Fp16, "overlapping ranges apply in the order written");
        check(plan("0:int8;", p) && p.at(0) == KvPrecision::Int8, "a trailing ';' leaves no rule");
    }

    // ---- a layer no rule names keeps --kv's format ----------------------------------------------
    {
        KvHybridPolicy p;
        check(plan("0-1:int8", p, KvPrecision::Nvfp4), "a partial spec over `--kv nvfp4` parses");
        check(p.at(0) == KvPrecision::Int8 && p.at(1) == KvPrecision::Int8, "the named layers take their rule's format");
        check(p.at(2) == KvPrecision::Nvfp4 && p.at(11) == KvPrecision::Nvfp4, "the unnamed layers keep --kv's format");
        check(plan("0-1:int8", p, KvPrecision::Fp16) && p.at(2) == KvPrecision::Fp16, "with --kv fp16 they stay fp16");
        check(kv_precision_of_flag("auto") == KvPrecision::Bf16 && kv_precision_of_flag("bf16") == KvPrecision::Bf16 &&
                  kv_precision_of_flag("fp16") == KvPrecision::Fp16 && kv_precision_of_flag("int8") == KvPrecision::Int8 &&
                  kv_precision_of_flag("nvfp4") == KvPrecision::Nvfp4 && kv_precision_of_flag("fp4") == KvPrecision::Nvfp4,
              "--kv maps onto the same formats --kv-hybrid names");
        check(plan("0-1:bf16;*:nvfp4", p, KvPrecision::Bf16) && p.at(0) == KvPrecision::Bf16 && p.at(2) == KvPrecision::Nvfp4,
              "bf16 format is accepted in --kv-hybrid rules");
    }

    // ---- `auto` never reaches past a smaller model ---------------------------------------------
    {
        KvHybridPolicy p;
        check(plan("auto", p, KvPrecision::Fp16, 1) && p.layers.size() == 1 && p.at(0) == KvPrecision::Int8,
              "`auto` on one attention layer: that layer is int8");
        check(plan("auto", p, KvPrecision::Fp16, 3) && p.count(KvPrecision::Int8) == 3,
              "`auto` on three: the two edges overlap, so every layer is int8");
        check(plan("auto", p, KvPrecision::Fp16, 4) && p.count(KvPrecision::Int8) == 4 && p.count(KvPrecision::Nvfp4) == 0,
              "`auto` on four: every layer is int8");
    }

    // ---- the byte budget ----------------------------------------------------------------------
    {
        check(kv_precision_bytes_per_cell(s, KvPrecision::Bf16) == 2048, "bf16 is 2,048 B/cell");
        check(kv_precision_bytes_per_cell(s, KvPrecision::Fp16) == 2048, "fp16 is 2,048 B/cell");
        check(kv_precision_bytes_per_cell(s, KvPrecision::Int8) == 1056, "int8 is 1,056 B/cell");
        check(kv_precision_bytes_per_cell(s, KvPrecision::Nvfp4) == 576, "nvfp4 is 576 B/cell");
        KvHybridPolicy p;
        plan("auto", p);
        // 8 cells = 2 whole pages of 4 cells; 4 int8 layers and 8 nvfp4 layers, 64 B of pool header each
        check(kv_hybrid_pool_bytes_for(s, p, 8) == 4 * (8 * 1056 + 64) + 8 * (8 * 576 + 64),
              "8 cells on `auto` is the per-layer pages plus the pool headers");
        check(kv_hybrid_pool_bytes_for(s, p, 0) == 12 * 64, "no cells still costs the per-layer headers");
        check(kv_hybrid_pool_bytes_for(s, p, 10) == 4 * (12 * 1056 + 64) + 8 * (12 * 576 + 64),
              "10 cells rounds up to 3 whole pages (the pools are paged)");
        KvHybridPolicy plain;
        plan("*:fp16", plain);
        check(kv_hybrid_pool_bytes_for(s, plain, 256 << 10) == 12 * ((uint64_t) (256 << 10) * 2048 + 64),
              "256K positions at fp16 is 12 layers of the whole context");
        // a hybrid plan at 256K, the number the fidelity/capacity trade is priced in
        const uint64_t hybrid = kv_hybrid_pool_bytes_for(s, p, 256 << 10);
        const uint64_t fp16 = kv_hybrid_pool_bytes_for(s, plain, 256 << 10);
        check(hybrid < fp16 && hybrid > 0, "the hybrid plan is smaller than fp16 everywhere");
        check(kv_hybrid_summary(s, p).find("8832 B/cell") != std::string::npos,
              "the summary states the per-cell footprint the budget uses");
    }

    // ---- refusals ------------------------------------------------------------------------------
    refused("0-1", "names no format");
    refused("0-1:q8", "is not a KV format");
    refused("five:int8", "is not an attention layer");
    refused("5-2:int8", "counts backwards");
    refused("0-12:int8", "does not have");
    refused("-13:int8", "does not have");
    refused("3-:int8", "a layer on both sides");
    refused("3-4x:int8", "junk");
    refused("0-1:int8:int8", "junk after the range");   // the last ':' splits, so the range becomes `0-1:int8`
    refused("0-1,:int8", "an empty range");
    refused("auto", "needs a model with full-attention layers", KvPrecision::Fp16, 0);

    // ---- the summary ---------------------------------------------------------------------------
    {
        KvHybridPolicy p;
        plan("auto", p);
        const std::string line = kv_hybrid_summary(s, p);
        check(line.find("auto: 12 attention layers (4 int8, 8 nvfp4)") == 0, "the summary names the spec and the mix: " + line);
    }

    // ---- no silent aliasing of q4_0 / q4 to KvPrecision::Nvfp4 ---------------------------------
    {
        KvPrecision out = KvPrecision::Bf16;
        std::string perr;
        check(!parse_kv_precision_flag("q4_0", out, perr), "parse_kv_precision_flag refuses q4_0 (no silent nvfp4 alias)");
        check(!parse_kv_precision_flag("q4", out, perr), "parse_kv_precision_flag refuses q4 (no silent nvfp4 alias)");
        check(parse_kv_precision_flag("nvfp4", out, perr) && out == KvPrecision::Nvfp4, "parse_kv_precision_flag accepts nvfp4");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
