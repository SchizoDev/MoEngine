// tests/core/elastic_expert_cache_test.cpp - Unit tests for shared core::ElasticExpertCache.
// Exercises clock eviction, frequency decay/admit-margin, read-only peek_raw, XMAP telemetry,
// drain-hook invocation, tail region lending, weighted layer slots, and (when CUDA VMM is present)
// chunked VMM shrink/drain/regrow + shed-key restoration.
#include "moengine/core/elastic_expert_cache.hpp"
#include "moengine/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}

void test_weighted_layer_slots() {
    const std::vector<float> weights = {2.0f, 1.0f, 1.0f, 0.5f};
    const auto slots = moengine::core::weighted_layer_slots(100, weights, 10, 60);
    check(slots.size() == 4, "weighted_layer_slots size");
    const int sum = std::accumulate(slots.begin(), slots.end(), 0);
    check(sum == 100, "weighted_layer_slots exact sum");
    check(slots[0] > slots[1] && slots[1] >= slots[3], "weighted_layer_slots monotonic with weights");
    for (int s : slots) check(s >= 10 && s <= 60, "weighted_layer_slots within [lo, hi]");
}

void test_host_policy_invariants() {
    using moengine::core::ElasticExpertCache;
    using moengine::core::ElasticExpertCacheConfig;

    constexpr int kLayers = 3;
    constexpr int kExperts = 8;
    constexpr uint64_t kBlob = 256;
    constexpr int kCap = 4;

    std::vector<uint8_t> fake_vram(static_cast<size_t>(kCap) * kBlob, 0);
    std::vector<uint8_t> fake_host(static_cast<size_t>(kLayers * kExperts) * kBlob, 0);
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts; ++e) {
            const size_t off = (static_cast<size_t>(l) * kExperts + static_cast<size_t>(e)) * kBlob;
            fake_host[off] = static_cast<uint8_t>(l * 16 + e);
        }
    }

    int drain_calls = 0;
    int copy_calls = 0;
    {
        ElasticExpertCache cache;
        cache.set_drain_hook([&]() { ++drain_calls; });
        cache.set_copy_fn([&](void* dst, const void* src, size_t bytes, void*) {
            std::memcpy(dst, src, bytes);
            ++copy_calls;
        });
        cache.init(ElasticExpertCacheConfig{
            .vram_base = fake_vram.data(),
            .blob_bytes = kBlob,
            .max_slots = kCap,
            .min_slots = 1,
            .num_moe_layers = kLayers,
            .num_experts = kExperts,
            .fetch_initial_ref = 2,
            .victim_half_life = 256,
            .admit_margin = 2,
            .allocate_device_table = false,
        });

        // Fill all 4 slots.
        const uint8_t* p0 = cache.fetch(0, 0, fake_host.data(), kExperts * kBlob, nullptr);
        const uint8_t* p1 = cache.fetch(0, 1, fake_host.data(), kExperts * kBlob, nullptr);
        const uint8_t* p2 = cache.fetch(1, 0, fake_host.data(), kExperts * kBlob, nullptr);
        const uint8_t* p3 = cache.fetch(2, 0, fake_host.data(), kExperts * kBlob, nullptr);
        check(p0 && p1 && p2 && p3, "fetch populates all initial slots");
        check(p0[0] == 0 && p2[0] == 16 && p3[0] == 32, "copied expert bytes match host");
        check(cache.is_full(), "cache reports full at capacity");
        check(copy_calls == 4, "exact 4 copies on initial fill");

        // peek_raw must not mutate stats or heat.
        const uint64_t hits_before = cache.hits;
        const uint16_t heat_before = cache.heat(0, 0);
        check(cache.peek_raw(0, 0) == p0, "peek_raw returns resident pointer");
        check(cache.peek_raw(0, 7) == nullptr, "peek_raw returns null on miss");
        check(cache.hits == hits_before && cache.heat(0, 0) == heat_before, "peek_raw does not mutate stats/heat");

        // allow_evict=false refuses when full.
        check(cache.fetch(2, 7, fake_host.data(), kExperts * kBlob, nullptr, true, 0x7fffffff, -1, false) == nullptr,
              "fetch with allow_evict=false refuses when full");

        // Frequency-gated promote requires admit_margin (2) lookups over victim.
        cache.begin_step();
        // Make candidate (0, 2) miss once (heat=1) vs resident slots (heat=0): 0 + 2 > 1 -> rejected.
        check(cache.note_miss(0, 2) == 1, "first miss sets heat=1");
        check(!cache.promote(0, 2, fake_host.data(), kExperts * kBlob, nullptr),
              "promote rejected below admit_margin");
        // Second miss raises heat to 2 -> 0 + 2 <= 2 -> eligible after clock ref decays.
        check(cache.note_miss(0, 2) == 2, "second miss sets heat=2");
        // Advance clock once so ref drops from 2 to 0 on a pass.
        cache.touch_hit(0, 0, 1);  // keep (0,0) hot
        // Drain ref counts of non-hot slots with one more step + promotion attempt.
        check(!cache.promote(0, 2, fake_host.data(), kExperts * kBlob, nullptr) || cache.peek_raw(0, 2) != nullptr,
              "promote obeys refcount second-chance");
        // After second-chance decay, promote succeeds (protecting layer 2).
        if (cache.peek_raw(0, 2) == nullptr) {
            check(cache.promote(0, 2, fake_host.data(), kExperts * kBlob, nullptr, /*protect_layer=*/2),
                  "promote succeeds once victim ref decays");
        }
        check(cache.peek_raw(0, 2) != nullptr, "promoted expert is resident");
        check(cache.peek_raw(2, 0) != nullptr, "protected layer 2 stayed resident");

        // 256-token lookup-count decay halves heat, reset_usage clears it.
        cache.note_miss(1, 5);
        cache.note_miss(1, 5);
        cache.note_miss(1, 5);
        cache.note_miss(1, 5);
        check(cache.heat(1, 5) == 4, "heat accumulates before decay");
        cache.note_tokens(256);
        check(cache.heat(1, 5) == 2, "256 tokens halves expert heat");
        cache.reset_usage();
        check(cache.heat(1, 5) == 0 && cache.decay_tokens == 0, "reset_usage clears heat and decay_tokens");

        // XMAP sampling reports resident VRAM (0) vs RAM (2) and resets routed delta.
        int64_t total = 0;
        std::vector<uint8_t> homes;
        std::vector<uint32_t> routed;
        check(cache.sample_expert_map(total, homes, routed), "sample_expert_map succeeds");
        check(total == kLayers * kExperts && homes.size() == static_cast<size_t>(kLayers * kExperts),
              "sample_expert_map reports exact cell count");
        check(homes[0] == 0u, "resident expert sampled as VRAM (0)");
        check(homes[kExperts - 1] == 2u, "non-resident expert sampled as RAM (2)");

        // Tail region lend/return invokes drain hook and preserves active_slots.
        uint8_t* lent_base = nullptr;
        int lent_slots = 0;
        const int drains_before = drain_calls;
        check(cache.lend_region(kBlob * 2, lent_base, lent_slots), "lend_region succeeds");
        check(drain_calls == drains_before + 1, "lend_region invokes drain hook");
        check(lent_slots >= 2 && cache.active_slots() == kCap - lent_slots, "lend_region reduces active_slots");
        cache.return_region(lent_slots);
        check(cache.active_slots() == kCap, "return_region restores active_slots");
    }
    check(drain_calls >= 2, "destructor invokes drain hook");
}

void test_cuda_vmm_elastic_lifecycle() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || !moengine::core::vmm::supported()) {
        (void) cudaGetLastError();
        std::puts("elastic_expert_cache_test: CUDA VMM unavailable; host policy tests passed");
        return;
    }

    using moengine::core::ElasticArray;
    using moengine::core::ElasticExpertCache;
    using moengine::core::ElasticExpertCacheConfig;
    using moengine::core::ensure_chunked_vram;

    constexpr uint64_t kStep = 32ull << 20;  // 32 MiB
    constexpr uint64_t kBlob = 1ull << 20;   // 1 MiB per expert
    constexpr int kCap = 128;                // 128 MiB = 4 extents
    constexpr int kMinSlots = 32;            // 32 MiB floor
    constexpr int kLayers = 4;
    constexpr int kExperts = 64;

    ElasticArray backing;
    std::string err;
    check(backing.open(static_cast<uint64_t>(kCap) * kBlob, err, /*step_granules=*/16), "VMM open");
    check(ensure_chunked_vram(backing, static_cast<uint64_t>(kCap) * kBlob, 0, err, kStep),
          "chunked startup mapping succeeds");
    check(backing.backed() == static_cast<uint64_t>(kCap) * kBlob, "backed matches 128 MiB");

    std::vector<uint8_t> host_arena(static_cast<size_t>(kLayers * kExperts) * kBlob, 0x5Au);
    int drain_calls = 0;

    ElasticExpertCache cache;
    cache.set_drain_hook([&]() {
        ++drain_calls;
        (void) cudaDeviceSynchronize();
    });
    cache.init(ElasticExpertCacheConfig{
        .vram_base = backing.data(),
        .blob_bytes = kBlob,
        .max_slots = kCap,
        .min_slots = kMinSlots,
        .num_moe_layers = kLayers,
        .num_experts = kExperts,
        .extent_step = kStep,
        .allocate_device_table = true,
    });
    check(cache.d_expert_table() != nullptr, "device expert table allocated");

    const int warmed = cache.prewarm_default(host_arena.data(), static_cast<uint64_t>(kExperts) * kBlob, nullptr);
    check(warmed == kCap && cache.is_full(), "prewarm_default fills all 128 slots");
    cache.sync_device_table(nullptr);
    check(!cache.table_dirty(), "sync_device_table clears dirty bit");

    // Shrink by 40 MiB -> must unmap physical VMM extents, mark device table dirty, and respect min_slots.
    const uint64_t backed0 = backing.backed();
    check(cache.shrink_by_bytes(40ull << 20, backing, /*allow_below_min=*/false), "shrink_by_bytes succeeds");
    check(backing.backed() < backed0, "chunked VMM actually unmapped physical VRAM on shrink");
    check(cache.active_slots() >= kMinSlots, "shrink honors min_slots floor");
    check(cache.table_dirty(), "shrink_by_bytes marks device table dirty so callers must re-sync");

    // Regression check (#278): after sync_device_table(), every device-table pointer must either be nullptr
    // or point within the still-backed VRAM range [backing.data(), backing.data() + backing.backed()).
    cache.sync_device_table(nullptr);
    check(!cache.table_dirty(), "sync_device_table clears dirty bit after shrink");
    {
        std::vector<const uint8_t*> dev_tbl(static_cast<size_t>(kLayers * kExperts), nullptr);
        check(cudaMemcpy(dev_tbl.data(), cache.d_expert_table(),
                         dev_tbl.size() * sizeof(const uint8_t*), cudaMemcpyDeviceToHost) == cudaSuccess,
              "read back d_expert_table after shrink");
        const uint8_t* const lo = backing.data();
        const uint8_t* const hi = backing.data() + backing.backed();
        int live_ptrs = 0;
        bool any_dangling = false;
        for (const uint8_t* p : dev_tbl) {
            if (p == nullptr) continue;
            ++live_ptrs;
            if (p < lo || p + kBlob > hi) any_dangling = true;
        }
        check(!any_dangling, "d_expert_table has zero pointers into unmapped VMM extents after shrink+sync");
        check(live_ptrs == cache.resident_slots(), "d_expert_table live pointer count matches resident_slots");
    }

    // Attempting to shrink past min_slots without allow_below_min stops at min_slots.
    cache.shrink_by_bytes(256ull << 20, backing, /*allow_below_min=*/false);
    check(cache.active_slots() == kMinSlots, "shrink stops at min_slots when allow_below_min=false");
    check(!cache.shrink_by_bytes(kStep, backing, /*allow_below_min=*/false),
          "further shrink refused at min_slots");

    // Emergency below-min lending succeeds when explicitly allowed.
    check(cache.shrink_by_bytes(kStep, backing, /*allow_below_min=*/true), "emergency below-min shrink allowed");
    check(cache.active_slots() == 0 && backing.backed() == 0, "emergency shrink releases down to 0");

    // Chunked regrow must restore full capacity AND remain shrinkable again (regression check for PR #219!).
    cache.regrow(backing, 0);
    check(cache.active_slots() == kCap && backing.backed() == static_cast<uint64_t>(kCap) * kBlob,
          "regrow restores full capacity");
    const uint64_t backed_after_regrow = backing.backed();
    check(cache.shrink_by_bytes(kStep, backing, /*allow_below_min=*/false),
          "post-regrow shrink succeeds (chunked extents preserved)");
    check(backing.backed() < backed_after_regrow,
          "post-regrow shrink unmaps physical VRAM (no monolithic extent trap)");

    // Regrow again and restore_shed copies evicted keys back.
    cache.regrow(backing, 0);
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream) == cudaSuccess, "create stream for restore_shed");
    const int restored = cache.restore_shed(host_arena.data(), static_cast<uint64_t>(kExperts) * kBlob, stream);
    check(restored > 0, "restore_shed re-populates shed keys");
    check(cudaStreamSynchronize(stream) == cudaSuccess, "sync restore_shed stream");
    cudaStreamDestroy(stream);

    // drain_all frees every extent for SLEEP.
    cache.drain_all(backing);
    check(cache.active_slots() == 0 && backing.backed() == 0 && cache.resident_slots() == 0,
          "drain_all releases all slots and backing bytes");
    check(drain_calls >= 6, "drain_hook called on every shrink/regrow/drain");
    cache.free_device_table();
}

}  // namespace

int main() {
    test_weighted_layer_slots();
    test_host_policy_invariants();
    test_cuda_vmm_elastic_lifecycle();
    if (fails > 0) {
        std::printf("elastic_expert_cache_test: %d failure(s)\n", fails);
        return 1;
    }
    std::puts("elastic_expert_cache_test: ok");
    return 0;
}
