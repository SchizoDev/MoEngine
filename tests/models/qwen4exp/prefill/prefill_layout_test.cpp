// prefill_layout_test - the prompt path's buffer layout against its sizing, without allocating device memory.
// `Prefill::bytes_needed` counts every buffer `init` carves, and the attention half's, the MoE half's and the
// hyper-connection rows' scratch share one region sized as the largest of them; `Prefill::layout_fits` carves the
// same sequence over a region of exactly that count and fails when a buffer or an aliased set overruns it, and also
// when the hc read that sums the MoE combine (the row scales, the normed rows' image) would write over the combine's
// inputs.  Swept over
// chunk sizes around every threshold (the FP4 minimum, the streamed walk, the largest chunk), with and without an
// expert source, a resident and a streamed KV, and the ring depths.  The expert layout is process-wide, so the layout
// is the argument: nvfp4 (every layer NVFP4 with a tail: the FP4 path), mixed (NVFP4 and K-quant layers),
// kquant (Q4_K / Q5_1), q2 (no native layout, as in the IQ and Q2_0 packs), mxfp8 (Qwen4-35B-A3B geometry,
// every layer MXFP8) and mixed_mx8 / mixed_mx8_fb (MXFP8 layers beside MMQ K-quant layers, and with a
// fallback layer that is neither).  Needs a CUDA device for the MMQ plan (exit 77 without).
#include "moengine/models/qwen4exp/decode/layout.hpp"
#include "moengine/models/qwen4exp/decode/session.hpp"
#include "moengine/models/qwen4exp/shape.hpp"
#include "moengine/kernels/cpu/expert_layout.hpp"
#include "moengine/models/qwen4exp/geometry.hpp"
#include "moengine/kernels/cpu/native_expert.hpp"
#include "moengine/models/qwen4exp/prefill/prefill.hpp"
#include "moengine/models/qwen4exp/prefill/moe_fused.hpp"
#include "moengine/prefill/moe_mmq.hpp"
#include "moengine/prefill/moe_mxfp8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace cpu = moengine::kernels::cpu;
using moengine::prefill::Prefill;

constexpr int kNvfp4 = 40, kQ8_0 = 8, kQ4K = 12, kQ51 = 7, kMxfp8 = 46;

void use_a3b_geometry(moengine::core::ModelGeometry& g) {
    using namespace moengine::models::qwen4exp;
    active_shape_index_ref() = kA3bShape;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_d_conv = 4;
    g.ssm_conv_channels = 2 * 128 * 16 + 128 * 32;
    g.ssm_value_dim = 128 * 32;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.idx_top_k = 2048;
    g.idx_block = 4;
    g.n_rot = 64;
    g.hc = 4;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_ff = 512;
    g.n_expert_used = 8;
    g.ple_dim = 128;
}

bool load_layout(const std::string& mode, moengine::core::ModelGeometry& g, std::string& err) {
    if (mode == "q2") return true;   // no layout: the IQ and Q2_0 packs'
    if (mode == "mxfp8") use_a3b_geometry(g);
    std::ostringstream t;
    t << "# experts v6: test\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        int gt = kNvfp4, dt = kNvfp4;
        if (mode == "kquant") { gt = kQ4K; dt = kQ51; }
        if (mode == "mixed" && l % 2 == 1) { gt = kQ4K; dt = kQ51; }
        if (mode == "mxfp8") { gt = kMxfp8; dt = kMxfp8; }
        if (mode == "mixed_mx8") {
            if (l % 2 == 0) { gt = kMxfp8; dt = kMxfp8; }
            else { gt = kQ4K; dt = kQ51; }
        }
        if (mode == "mixed_mx8_fb") {
            if (l % 3 == 0) { gt = kMxfp8; dt = kMxfp8; }
            else if (l % 3 == 1) { gt = kQ4K; dt = kQ51; }
            else { gt = kMxfp8; dt = kQ8_0; }   // gate MXFP8 is not MMQ, down Q8_0 is: the FP16 fallback
        }
        cpu::NativeFmt f;
        if (!cpu::native_fmt(gt, dt, g.n_embd, g.n_ff, f, err)) return false;
        t << l << ' ' << gt << ' ' << dt << ' ' << off << ' ' << f.bytes << '\n';
        off += f.bytes * (uint64_t) g.n_expert;
    }
    return cpu::expert_layout_load_text(t.str(), g.n_layers, g.n_expert, err, g.n_embd, g.n_ff);
}

// The old pure-MXFP8 sizing inherited moe_bufs_mmq()'s FP32 GU / H and q8_1 Xq / Hq, plus the unconditional DQ ring
// and MMQ's ids_identity.  The pure layout saves these bytes against the new mx8_bufs / gated carve.
uint64_t old_mmq_excess(const moengine::core::ModelGeometry& g, size_t T) {
    const size_t tk = T * (size_t) g.n_expert_used;
    const auto take_bytes = [](uint64_t bytes) { return (bytes + 256 + 255) & ~255ull; };
    const auto take_n = [&](uint64_t n, uint64_t elem) { return take_bytes(n * elem); };
    const uint64_t old_bufs = take_n(tk * 2 * (uint64_t) g.n_ff, sizeof(float)) +
                              take_n(tk * (uint64_t) g.n_ff, sizeof(float)) +
                              take_n(moengine::prefill::mmq::q8_bytes((int64_t) tk, g.n_embd), 1) +
                              take_n(moengine::prefill::mmq::q8_bytes((int64_t) tk, g.n_ff), 1);
    const uint64_t new_hq = ((moengine::prefill::mxfp8::act_bytes((int64_t) tk, g.n_ff) + 255) & ~(size_t) 255) +
                            ((moengine::prefill::mxfp8::kTableMax * sizeof(unsigned long long) + 255) & ~(size_t) 255) +
                            (((moengine::prefill::mxfp8::kTableMax + 1) * sizeof(int32_t) + 255) & ~(size_t) 255);
    const uint64_t new_bufs =
        take_n((moengine::prefill::fused::group_bytes((int64_t) tk, (int) g.n_expert) + 3) / 4, sizeof(float)) +
        take_n((tk * (uint64_t) g.n_ff * sizeof(uint16_t) + 3) / 4, sizeof(float)) +
        take_n((moengine::prefill::mxfp8::act_bytes((int64_t) T, g.n_embd) + 255) & ~(size_t) 255, 1) +
        take_n(new_hq, 1);
    uint64_t old_extra = take_n(tk, sizeof(int32_t));   // ids_identity
    for (int i = 0; i < 8; ++i) {                      // DQ dequant ring
        old_extra += take_n(2 * (uint64_t) g.n_ff * (uint64_t) g.n_embd, sizeof(uint16_t));
        old_extra += take_n((uint64_t) g.n_embd * (uint64_t) g.n_ff, sizeof(uint16_t));
    }
    return old_bufs + old_extra - new_bufs;
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const std::string mode = argc > 1 ? argv[1] : "nvfp4";
    moengine::core::ModelGeometry g;
    std::string err;
    if (!load_layout(mode, g, err)) {
        std::printf("layout %s: %s\n", mode.c_str(), err.c_str());
        return 1;
    }
    int fails = 0, cases = 0;
    uint64_t worst_headroom = ~0ull;
    for (int kv_mode : {0, 1}) {
        moengine::core::SessionState ss;
        moengine::core::QsaState qs;
        qs.max_cells = 300000;
        qs.kv_mode = kv_mode;
        qs.kv_int8 = true;
        qs.n_pages = 1024;
        ss.qsa_states = &qs;
        for (int64_t stream_min : {int64_t{1024}, int64_t{6144}}) {
            Prefill::set_stream_all_min(stream_min);
            for (int ring : {9, 40, 256, 384}) {
                Prefill::set_ring_depth(ring);
                uint64_t prev_need = 0;
                for (int64_t T : {1, 63, 256, 1023, 1024, 1025, 2048, 4096, 6143, 6144, 8192, 16384, 16385, 32768}) {
                    const uint64_t need = Prefill::bytes_needed(g, ss, T);
                    if (need < prev_need) {
                        ++fails;
                        std::printf("  FAIL non-monotone bytes_needed layout=%s kv_mode=%d stream_min=%lld ring=%d T=%lld: %llu < %llu\n",
                                    mode.c_str(), kv_mode, (long long) stream_min, ring, (long long) T,
                                    (unsigned long long) need, (unsigned long long) prev_need);
                    }
                    prev_need = need;
                    for (bool src : {true, false}) {
                        uint64_t used = 0, cap = 0;
                        const bool ok = Prefill::layout_fits(g, ss, T, src, &used, &cap);
                        ++cases;
                        if (cap >= used) worst_headroom = std::min<uint64_t>(worst_headroom, cap - used);
                        if (!ok) {
                            ++fails;
                            std::printf("  FAIL layout=%s kv_mode=%d stream_min=%lld ring=%d T=%lld src=%d: used %llu of %llu\n",
                                        mode.c_str(), kv_mode, (long long) stream_min, ring, (long long) T, (int) src,
                                        (unsigned long long) used, (unsigned long long) cap);
                        }
                    }
                }
            }
        }
        if (mode == "nvfp4") {
            Prefill::set_ring_depth(384);
            Prefill::set_stream_all_min(1024);
            const uint64_t b1024 = Prefill::bytes_needed(g, ss, 18688);
            Prefill::set_stream_all_min(6144);
            const uint64_t b6144 = Prefill::bytes_needed(g, ss, 18688);
            ++cases;
            if (b6144 != b1024) {
                ++fails;
                std::printf("  FAIL nvfp4 fp4_fused bytes_needed depends on stream_min: %llu (6144) vs %llu (1024)\n",
                            (unsigned long long) b6144, (unsigned long long) b1024);
            }
        }
        if (mode == "mxfp8") {
            Prefill::set_ring_depth(384);
            Prefill::set_stream_all_min(1024);
            const uint64_t saved = old_mmq_excess(g, 32768);
            ++cases;
            if (saved < (1700ull << 20) || saved > (1900ull << 20)) {
                ++fails;
                std::printf("  FAIL mxfp8 savings at T=32768: %.1f MiB, expected ~1.7-1.8 GiB\n",
                            (double) saved / (1024.0 * 1024.0));
            } else {
                std::printf("layout mxfp8 T=32768 savings vs old MMQ sizing: %.1f MiB\n",
                            (double) saved / (1024.0 * 1024.0));
            }
            const int64_t ts[] = {1023, 1024, 2048, 4096, 6143, 6144, 16384};
            for (int64_t stream_min : {int64_t{6144}, int64_t{1024}}) {
                Prefill::set_stream_all_min(stream_min);
                uint64_t prev_need = 0;
                for (int64_t T : ts) {
                    const uint64_t need = Prefill::bytes_needed(g, ss, T);
                    ++cases;
                    if (prev_need > 0 && need < prev_need) {
                        ++fails;
                        std::printf("  FAIL mxfp8 non-monotone bytes_needed stream_min=%lld T=%lld: %llu < %llu\n",
                                    (long long) stream_min, (long long) T, (unsigned long long) need,
                                    (unsigned long long) prev_need);
                    }
                    prev_need = need;
                    const int ahead = (int) std::min<int64_t>(64, T / 32);
                    const int narrow = std::min(384, std::min(256, 32 + 2 * ahead));
                    const bool narrow_needed = T < 1024 || (stream_min == 6144 && T < 6144);
                    const int expected = narrow_needed ? narrow : (T >= 16384 ? 384 : 256);
                    const int got = (int) Prefill::ring_slots_for(T);
                    if (got != expected) {
                        ++fails;
                        std::printf("  FAIL mxfp8 ring_slots stream_min=%lld T=%lld: %d != %d\n",
                                    (long long) stream_min, (long long) T, got, expected);
                    }
                }
            }
        }
        ss.qsa_states = nullptr;
    }
    std::printf("layout %s: %d cases, %d failed, least headroom %llu B\n", mode.c_str(), cases, fails,
                (unsigned long long) (worst_headroom == ~0ull ? 0 : worst_headroom));
    return fails ? 1 : 0;
}
