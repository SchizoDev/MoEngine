// tests/core/residency_ladder_test.cpp - progressive VRAM shedding: the L0 -> L1 -> L2 -> L3 -> L0 rounds, 128 MiB
// granule alignment and the zero-SSD-write invariant (CPU only).
#include "moengine/core/residency_ladder.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

using namespace moengine::core;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

constexpr uint64_t kMib = 1ull << 20;
constexpr uint64_t G = kShedGranuleBytes;

/// A sink that records every request and pretends the whole 128 MiB granule round moved.  The ladder has no write
/// operation at all: the callbacks below are the only device work it can ask for.
struct RecordingSink {
    uint64_t cache = 0, experts = 0, weights = 0;      // dropped
    uint64_t map_experts = 0, map_weights = 0;         // mapped back
    uint64_t requests = 0;
    bool aligned = true;
    bool refuse = false;

    uint64_t req(uint64_t bytes) {
        ++requests;
        if (bytes % G != 0) aligned = false;
        return refuse ? 0 : bytes;
    }
    ResidencySink make() {
        return ResidencySink{
            [this](uint64_t b) { const uint64_t m = req(b); cache += m; return m; },
            [this](uint64_t b) { const uint64_t m = req(b); experts += m; return m; },
            [this](uint64_t b) { const uint64_t m = req(b); weights += m; return m; },
            [this](uint64_t b) { const uint64_t m = req(b); map_experts += m; return m; },
            [this](uint64_t b) { const uint64_t m = req(b); map_weights += m; return m; },
        };
    }
};

ResidencyRegions gib_regions() {
    return ResidencyRegions{300 * kMib, 512 * kMib, 64 * kMib, 200 * kMib};
}

}  // namespace

int main() {
    // ---- the sizes are granule aligned on the way in
    {
        RecordingSink rec;
        ResidencyLadder ladder(gib_regions(), rec.make());
        const ResidencyRegions& total = ladder.regions();
        check(G == 128 * kMib, "the shedding granule is 128 MiB");
        check(total.weights == 384 * kMib && total.experts == 512 * kMib && total.kv == 128 * kMib &&
                  total.cache == 256 * kMib,
              "every class rounds up to whole 128 MiB granules");
        check(ResidencyLadder::granule_up(1) == G && ResidencyLadder::granule_up(G) == G &&
                  ResidencyLadder::granule_down(G - 1) == 0,
              "the granule rounding");
        check(ResidencyLadder::granule_up(0) == 0, "zero stays zero");

        const ResidencyInventory inv = ladder.inventory();
        check(inv.level == ResidencyLevel::L0Hot && std::strcmp(residency_level_name(inv.level), "L0") == 0,
              "a fresh ladder is hot");
        check(inv.resident_bytes() == 1280 * kMib && inv.shed_bytes() == 0, "everything is resident at L0");
        check(inv.kv == 128 * kMib && inv.ssd_writes() == 0, "KV is resident and the SSD has no writes");
        for (uint64_t v : {inv.weights, inv.experts, inv.kv, inv.cache, inv.weights_total, inv.experts_total})
            check(v % G == 0, "every inventory figure is a whole granule");
    }

    // ---- L0 -> L1 -> L2 -> L3 -> L0, cache first, weights before experts on the way back
    {
        RecordingSink rec;
        ResidencyLadder ladder(gib_regions(), rec.make());
        const uint64_t kv = ladder.inventory().kv;

        const ResidencyMove trimmed = ladder.trim_cache(128 * kMib);
        check(trimmed.cache == 128 * kMib && trimmed.experts == 0 && trimmed.weights == 0,
              "TRIM_CACHE drops the warm cache only");
        check(ladder.level() == ResidencyLevel::L0Hot && ladder.inventory().cache == 128 * kMib,
              "trimming the cache does not move the level");
        check(ladder.inventory().kv == kv && ladder.ssd_writes() == 0, "KV is untouched and the SSD is not written");

        const ResidencyMove to_cache = ladder.lend(128 * kMib);
        check(to_cache.cache == 128 * kMib && ladder.inventory().cache == 0, "a lend spends the cache before a level");
        check(ladder.level() == ResidencyLevel::L0Hot, "lending only cache is still L0");

        const ResidencyMove to_l1 = ladder.lend(512 * kMib);
        check(to_l1.experts == 512 * kMib && to_l1.weights == 0, "the experts go first");
        check(ladder.level() == ResidencyLevel::L1ExpertShed && ladder.inventory().experts_shed == 512 * kMib,
              "L1 is experts shed");
        check(ladder.inventory().kv == kv, "the KV survives L1");

        const ResidencyMove to_l2 = ladder.lend(128 * kMib);
        check(to_l2.weights == 128 * kMib && ladder.inventory().weights == 256 * kMib,
              "L2 sheds dense weights in granules");
        check(ladder.level() == ResidencyLevel::L2LayerShed, "L2 is a partly shed dense tier");

        const ResidencyMove to_l3 = ladder.lend(16 * 1024 * kMib);
        check(to_l3.weights == 256 * kMib && to_l3.requested == 256 * kMib, "a lend past the model stops at its weights");
        check(ladder.level() == ResidencyLevel::L3KvOnly && ladder.inventory().resident_bytes() == kv,
              "L3 leaves only KV resident");
        check(ladder.inventory().shed_bytes() == 896 * kMib && ladder.ssd_writes() == 0,
              "L3 shed the experts and every weight without an SSD write");

        const ResidencyMove back_l2 = ladder.reclaim(128 * kMib);
        check(back_l2.weights == 128 * kMib && ladder.level() == ResidencyLevel::L2LayerShed,
              "reclaim maps dense weights before experts");
        const ResidencyMove back_l0 = ladder.reclaim(UINT64_MAX);
        check(back_l0.weights == 256 * kMib && back_l0.experts == 512 * kMib && back_l0.to == ResidencyLevel::L0Hot,
              "RECLAIM_VRAM maps the rest back to L0");
        check(ladder.inventory().weights == 384 * kMib && ladder.inventory().experts == 512 * kMib &&
                  ladder.inventory().cache == 0 && ladder.inventory().resident_bytes() == 1024 * kMib &&
                  ladder.inventory().shed_bytes() == 0,
              "the ladder is whole again (the trimmed cache refills on use)");
        check(ladder.inventory().kv == kv, "KV never moved through the whole round");
        check(rec.aligned, "every sink request was a whole 128 MiB granule");
        check(rec.weights == 384 * kMib && rec.map_weights == 384 * kMib && rec.experts == 512 * kMib &&
                  rec.map_experts == 512 * kMib && rec.cache == 256 * kMib,
              "the sink saw exactly the shed and mapped bytes");
        check(ladder.ssd_writes() == 0 && rec.requests > 0, "zero SSD writes over the whole ladder");
    }

    // ---- one granule minimum, a model without a seam stays put, and the level rules per model shape
    {
        RecordingSink rec;
        ResidencyLadder one(ResidencyRegions{0, 0, 128 * kMib, 128 * kMib}, rec.make());
        const ResidencyMove m = one.lend(1);
        check(m.requested == G && m.cache == G && one.inventory().cache == 0, "a lend of one byte takes one granule");
        check(one.reclaim(1).bytes() == 0, "there is nothing to reclaim after a cache trim");

        ResidencyLadder sealed(gib_regions(), ResidencySink{});
        const ResidencyMove refused = sealed.lend(1024 * kMib);
        check(refused.requested > 0 && refused.bytes() == 0 && sealed.level() == ResidencyLevel::L0Hot,
              "a model with no shedding seam stays resident");

        RecordingSink rec2;
        ResidencyLadder dense(ResidencyRegions{256 * kMib, 0, 128 * kMib, 0}, rec2.make());
        check(dense.lend(256 * kMib).to == ResidencyLevel::L3KvOnly, "a dense model's shed weights are L3");
        check(dense.reclaim(UINT64_MAX).to == ResidencyLevel::L0Hot, "and map back to L0");

        RecordingSink rec3;
        ResidencyLadder moe(ResidencyRegions{0, 256 * kMib, 128 * kMib, 0}, rec3.make());
        const ResidencyMove e = moe.lend(256 * kMib);
        check(e.experts == 256 * kMib && e.to == ResidencyLevel::L1ExpertShed,
              "a model with no dense weights stops at L1");

        RecordingSink rec4;
        ResidencyLadder empty(ResidencyRegions{}, rec4.make());
        check(empty.inventory().resident_bytes() == 0 && empty.lend(G).bytes() == 0 && empty.reclaim(G).bytes() == 0 &&
                  empty.trim_cache(G).bytes() == 0,
              "an empty ladder moves nothing");
        check(empty.ssd_writes() == 0, "an empty ladder writes nothing to the SSD");
    }

    // ---- a sink that refuses part of a round never corrupts the accounting
    {
        RecordingSink rec;
        rec.refuse = true;
        ResidencyLadder ladder(gib_regions(), rec.make());
        const ResidencyMove m = ladder.lend(1024 * kMib);
        check(m.bytes() == 0 && ladder.level() == ResidencyLevel::L0Hot &&
                  ladder.inventory().resident_bytes() == 1280 * kMib,
              "a refusing sink leaves every class resident");
        check(rec.aligned && ladder.ssd_writes() == 0, "even a refusal stays granule aligned with no SSD write");
    }

    if (fails == 0) std::printf("residency_ladder_test: ok\n");
    return fails == 0 ? 0 : 1;
}
