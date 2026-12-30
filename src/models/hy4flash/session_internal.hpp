// src/models/hy4flash/session_internal.hpp - shared scratch structs and helpers across Hy4Session TUs.
#pragma once

#include "models/hy4flash/session.hpp"

#include "moengine/core/conversation_cache.hpp"
#include "moengine/core/diag.hpp"
#include "moengine/kernels/bf16_gemv.hpp"
#include "moengine/kernels/cpu/native_expert.hpp"
#include "moengine/kernels/logprobs.hpp"
#include "moengine/kernels/mhc.hpp"
#include "moengine/kernels/router.hpp"
#include "moengine/kernels/sampler.hpp"
#include "moengine/log.hpp"
#include "moengine/platform/compiler.hpp"
#include "moengine/prefill/moe_fp4.hpp"
#include "models/hy4flash/kernels/hy4_kernels.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <thread>
#include <vector>


namespace moengine::models::hy4flash {

using namespace moengine::models::hy4flash::kernels;


struct CpuExpertJob {
    int expert_id = 0;
    const uint8_t* blob = nullptr;
    std::vector<int> token_idx;     // token row t in [0, T)
    std::vector<int> pair_idx;      // flat pair t * K + k
};

struct FetchCand {
    uint16_t heat = 0;
    int cnt = 0;
    int e = 0;
};

// Adaptive PCIe-fetch vs. CPU split (ported from Basalt's bus_regime / adaptive_bus_count / update_bus_share):
// a miss-window of <=2 tokens is regime 0, longer speculative/verify windows regime 1; each regime learns the share
// of missed expert blobs the PCIe fetch stream takes so it finishes beside the CPU pool instead of delaying it.
constexpr int kBusRegimes = 2;
constexpr float kBusShareInit = 0.50f;
constexpr float kBusShareMin = 0.12f;
constexpr float kBusShareMax = 0.70f;
constexpr float kBusShareStep = 0.005f;
constexpr float kBusShareFastStep = 0.025f;
constexpr uint32_t kBusShareFastObs = 48;

inline int bus_regime(int n_tokens) { return n_tokens <= 2 ? 0 : 1; }

inline int adaptive_bus_count(int misses, float share) {
    if (misses <= 0) return 0;
    const float s = std::clamp(share, kBusShareMin, kBusShareMax);
    int want = (s > 0.55f) ? static_cast<int>(static_cast<float>(misses) * s + 0.5f)
                           : static_cast<int>(static_cast<float>(misses) * s);
    if (want == 0 && misses >= 2) want = 1;
    return std::clamp(want, 0, misses);
}

inline float update_bus_share(float share, bool bus_busy, uint32_t obs) {
    const float step = obs < kBusShareFastObs ? kBusShareFastStep : kBusShareStep;
    const float next = share + (bus_busy ? -step : step);
    return std::clamp(next, kBusShareMin, kBusShareMax);
}

inline uint32_t doorbell_host_seq_load(const kernels::Hy4DoorbellLayer* lay) {
    return std::atomic_ref<uint32_t>(const_cast<uint32_t&>(lay->seq)).load(std::memory_order_acquire);
}

inline void doorbell_host_done_store(kernels::Hy4DoorbellLayer* lay, uint32_t win_seq) {
    std::atomic_ref<uint32_t>(lay->done).store(win_seq, std::memory_order_release);
}

inline int decode_ctx_bucket(int64_t pos, int T, int index_topk) {
    if (pos + T <= 31) return 0;
    if (pos + T <= index_topk) return 1;
    const int64_t need_grp = (pos + T - 1) / 4;
    if (need_grp <= 1024) return 2;
    if (need_grp <= 2048) return 3;
    if (need_grp <= 4096) return 4;
    if (need_grp <= 8192) return 5;
    if (need_grp <= 16384) return 6;
    if (need_grp <= 32768) return 7;
    if (need_grp <= 65536) return 8;
    return 9;
}

inline int decode_ctx_bucket_groups(int bucket, int64_t max_ctx) {
    const int max_g = static_cast<int>((max_ctx + 3) / 4);
    switch (bucket) {
        case 2: return std::min(max_g, 1024);
        case 3: return std::min(max_g, 2048);
        case 4: return std::min(max_g, 4096);
        case 5: return std::min(max_g, 8192);
        case 6: return std::min(max_g, 16384);
        case 7: return std::min(max_g, 32768);
        case 8: return std::min(max_g, 65536);
        default: return max_g;
    }
}


/// Pre-allocated per-model scratch vectors for LatentMoE routing/grouping (zero per-layer heap allocations).
struct Hy4MoeScratch {
    std::vector<FetchCand> fetch_cands;
    std::vector<int> fetch_order;
    std::vector<int> exp_counts;
    std::vector<int> eid_to_cpu;
    std::vector<int> eid_to_gpu;
    std::vector<CpuExpertJob> cpu_jobs;
    std::vector<moengine::kernels::cpu::ExpertJobMulti> pool_jobs;
    std::vector<uint8_t> act_buf;
    std::vector<uint8_t> tok_need_cpu;
    std::vector<int> gpu_eids;
    std::vector<std::vector<int>> gpu_tok_lists;
    std::vector<std::vector<int>> gpu_pair_lists;
    std::vector<std::pair<uint16_t, int>> promo_candidates;  // (freq, expert_id)
    std::vector<float> doorbell_cpu_slots;                   // cacheable host RAM [kHy4DoorbellMaxPairs * latent]
};

/// Shared H2D completion events for pinned host input/Engram staging (serialized engine thread, owned by slot 0).
struct Hy4SharedH2dSync {
    void* inputs_ev = nullptr;               // cudaEvent_t recorded after h_flat_tokens_ / h_mrope_pos_ H2D
    bool inputs_recorded = false;
    std::vector<void*> engram_ev;            // per-Engram-layer cudaEvent_t recorded after h_engram_{raw,mask}_ H2D
    std::vector<bool> engram_recorded;
};

/// Shared non-evicting PCIe fetch scratch for selected decode misses (serialized engine thread, owned by slot 0).
struct Hy4FetchScratch {
    static constexpr int kSlots = 32;
    uint8_t* buf = nullptr;
    int slots = 0;
    uint64_t slot_bytes = 0;
    void* copy_stream = nullptr;   // non-blocking stream for miss-blob H2D copies
    void* copy_ev = nullptr;       // recorded after this layer's fetch copies
    void* release_ev = nullptr;    // recorded on the compute stream after fetched experts are consumed
    bool released = false;
    float bus_share[kBusRegimes] = {kBusShareInit, kBusShareInit};
    uint32_t observations[kBusRegimes] = {0, 0};

    Hy4FetchScratch() = default;
    ~Hy4FetchScratch();
    Hy4FetchScratch(const Hy4FetchScratch&) = delete;
    Hy4FetchScratch& operator=(const Hy4FetchScratch&) = delete;
};

/// Shared double-buffered prefill expert streaming state (serialized engine thread, owned by slot 0, aliased by siblings).
struct Hy4PrefillStage {
    static constexpr int kDefaultBatch = 64;
    static constexpr int kMinBatch = 32;

    uint8_t* d_buf[2] = {nullptr, nullptr};
    uint64_t buf_bytes = 0;
    int num_bufs = 0;
    int batch_cap = 0;

    void* copy_stream = nullptr;
    void* copy_done[2] = {nullptr, nullptr};
    void* compute_done[2] = {nullptr, nullptr};
    bool copy_done_recorded[2] = {false, false};
    bool compute_done_recorded[2] = {false, false};

    int32_t* h_bounds[2] = {nullptr, nullptr};
    int32_t* h_ids[2] = {nullptr, nullptr};
    int32_t* h_dst_ids[2] = {nullptr, nullptr};
    unsigned long long* h_blobs[2] = {nullptr, nullptr};

    int32_t* d_bounds[2] = {nullptr, nullptr};
    int32_t* d_ids[2] = {nullptr, nullptr};
    int32_t* d_dst_ids[2] = {nullptr, nullptr};
    unsigned long long* d_blobs[2] = {nullptr, nullptr};

    std::vector<int> active_scratch;
};


}  // namespace moengine::models::hy4flash
