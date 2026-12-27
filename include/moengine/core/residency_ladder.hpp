// include/moengine/core/residency_ladder.hpp - progressive VRAM shedding on one uniform granule, L0 (hot) to L3 (KV only).
//
// The arbitrator drops a model's VRAM a class at a time: warm cache first (nothing needs re-reading), then the routed
// expert slabs (L1), then the dense weights in whole 128 MiB granules (L2, part of them), and finally all of them (L3).
// KV is never shed here: it is recomputed or parked in host RAM, never written to the SSD, and live cells stay
// resident at every level.  A shed weight is unmapped, not copied: the model reads it from the pack file again when it
// is mapped back, so the ladder has no write path at all and its SSD is strictly read-only.
//
// Every size and every request is a multiple of kShedGranuleBytes, so the levels a model passes through are the same
// whatever the class sizes are, and a lend that cannot fill a whole granule does not move anything.
#pragma once

#include <cstdint>
#include <functional>

namespace moengine::core {

/// The VMM granule of every shed and map round: 128 MiB.
inline constexpr uint64_t kShedGranuleBytes = 128ull << 20;

/// The four residency levels the memory arbitrator drives, hottest first.
enum class ResidencyLevel : uint8_t {
    L0Hot = 0,        ///< dense weights, experts, KV and cache all in VRAM
    L1ExpertShed = 1, ///< routed experts lent back; dense weights and KV resident
    L2LayerShed = 2,  ///< experts and part of the dense weights lent back; KV resident
    L3KvOnly = 3,     ///< every weight lent back; only KV (and the pinned floor) resident
};

/// "L0" .. "L3", the spelling the control pipe's replies use.
const char* residency_level_name(ResidencyLevel level);

/// What the model holds in VRAM now, per shedding class.  The constructor of ResidencyLadder rounds every class up to
/// whole granules, so the ladder's own figures are the granule-aligned ones.
struct ResidencyRegions {
    uint64_t weights = 0;  ///< dense weights: shed at L2, re-read from the pack file (read-only) when mapped back
    uint64_t experts = 0;  ///< routed expert slabs: shed first, also re-read from the pack file
    uint64_t kv = 0;       ///< live KV and recurrent state: never shed here
    uint64_t cache = 0;    ///< warm, unreferenced prefix blocks or a weight cache: trimmed before any level changes
};

/// The device operations a shed or map round asks a model for.  Each takes a whole number of granules and returns the
/// bytes it really moved (a class with no seam installed returns 0 and stays resident).  There is deliberately no write
/// operation: dropping is an unmap, restoring is a read from the pack.
struct ResidencySink {
    std::function<uint64_t(uint64_t bytes)> trim_cache;   ///< drop warm cache (no re-read cost)
    std::function<uint64_t(uint64_t bytes)> drop_experts; ///< unmap expert slabs
    std::function<uint64_t(uint64_t bytes)> drop_weights; ///< unmap dense weights
    std::function<uint64_t(uint64_t bytes)> map_experts;  ///< map expert slabs again, read from the pack
    std::function<uint64_t(uint64_t bytes)> map_weights;  ///< map dense weights again, read from the pack
};

/// What one call moved and where the ladder ended.
struct ResidencyMove {
    ResidencyLevel from = ResidencyLevel::L0Hot;
    ResidencyLevel to = ResidencyLevel::L0Hot;
    uint64_t requested = 0;   ///< the target, rounded up to granules and capped to what the caller asked to move
    uint64_t cache = 0;
    uint64_t experts = 0;
    uint64_t weights = 0;

    uint64_t bytes() const { return cache + experts + weights; }
};

/// The residency reading the control pipe's CACHE_INVENTORY (and every move) answers with.
struct ResidencyInventory {
    ResidencyLevel level = ResidencyLevel::L0Hot;
    uint64_t weights = 0, experts = 0, kv = 0, cache = 0;   ///< resident now, in granules
    uint64_t weights_total = 0, experts_total = 0, cache_total = 0;
    uint64_t weights_shed = 0, experts_shed = 0;            ///< unmapped, waiting for a read-only reload
    uint64_t granule_bytes = kShedGranuleBytes;

    /// Every byte in VRAM the ladder accounts for (KV included), and the part a reclaim can map back.
    uint64_t resident_bytes() const { return weights + experts + kv + cache; }
    uint64_t shed_bytes() const { return weights_shed + experts_shed; }
    /// Strictly read-only SSD: a dropped slab is unmapped, never copied, so this is always zero.  It is a field of the
    /// reading (not a counter kept by hand) because the ladder has no write path to count.
    uint64_t ssd_writes() const { return 0; }
};

/// The ladder itself: byte accounting plus the order in which classes are shed and mapped back.  Not thread-safe; the
/// serving thread drives it between requests.
class ResidencyLadder {
public:
    /// `regions` and `sink` are copied.  Every class size is rounded up to a whole granule.
    explicit ResidencyLadder(ResidencyRegions regions, ResidencySink sink = {});

    static uint64_t granule_up(uint64_t bytes);
    static uint64_t granule_down(uint64_t bytes);

    ResidencyLevel level() const { return level_of(); }
    const ResidencyRegions& regions() const { return total_; }
    const ResidencyRegions& resident() const { return resident_; }
    uint64_t shed_bytes() const;

    /// LEND_VRAM <mib>: shed up to `bytes`, cache first, then experts, then dense weights, in whole granules.  The
    /// result reports what the sink really moved; a class it cannot drop stays resident and the level reflects that.
    ResidencyMove lend(uint64_t bytes);
    /// RECLAIM_VRAM [mib]: map back what a lend dropped, dense weights before experts, in whole granules.  `bytes` is
    /// capped to what is shed; UINT64_MAX maps everything.
    ResidencyMove reclaim(uint64_t bytes);
    /// TRIM_CACHE <mib>: drop warm cache only.  Never touches KV or a weight a request needs, and moves no level.
    ResidencyMove trim_cache(uint64_t bytes);

    /// CACHE_INVENTORY: the levels, the resident classes, the shed bytes and the (always zero) SSD writes.
    ResidencyInventory inventory() const;

    /// The number of SSD writes this ladder has ever caused: 0, by construction.  A weight read back from the pack
    /// is a read, and nothing here copies a byte to the disk.
    uint64_t ssd_writes() const { return 0; }

private:
    /// Moves up to `bytes` of one class out of VRAM; returns what the sink moved (granule aligned, at most `bytes`).
    uint64_t shed_class(uint64_t bytes, std::function<uint64_t(uint64_t)>& sink, uint64_t& resident, uint64_t& shed);
    /// Maps up to `bytes` of one class back; returns what the sink mapped.
    uint64_t map_class(uint64_t bytes, std::function<uint64_t(uint64_t)>& sink, uint64_t& resident, uint64_t& shed);
    ResidencyLevel level_of() const;

    ResidencyRegions total_;
    ResidencyRegions resident_;
    ResidencySink sink_;
    uint64_t weights_shed_ = 0, experts_shed_ = 0;
};

}  // namespace moengine::core
