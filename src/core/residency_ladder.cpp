// src/core/residency_ladder.cpp - the granule arithmetic and class order of progressive VRAM shedding.  See
// moengine/core/residency_ladder.hpp.
#include "moengine/core/residency_ladder.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>

namespace moengine::core {

const char* residency_level_name(ResidencyLevel level) {
    switch (level) {
        case ResidencyLevel::L0Hot: return "L0";
        case ResidencyLevel::L1ExpertShed: return "L1";
        case ResidencyLevel::L2LayerShed: return "L2";
        case ResidencyLevel::L3KvOnly: return "L3";
    }
    return "L0";
}

uint64_t ResidencyLadder::granule_up(uint64_t bytes) {
    if (bytes == 0) return 0;
    const uint64_t g = kShedGranuleBytes;
    if (bytes > UINT64_MAX - (g - 1)) return UINT64_MAX / g * g;
    return (bytes + g - 1) / g * g;
}

uint64_t ResidencyLadder::granule_down(uint64_t bytes) { return bytes / kShedGranuleBytes * kShedGranuleBytes; }

ResidencyLadder::ResidencyLadder(ResidencyRegions regions, ResidencySink sink) : sink_(std::move(sink)) {
    total_.weights = granule_up(regions.weights);
    total_.experts = granule_up(regions.experts);
    total_.kv = granule_up(regions.kv);
    total_.cache = granule_up(regions.cache);
    resident_ = total_;
}

uint64_t ResidencyLadder::shed_bytes() const { return weights_shed_ + experts_shed_; }

ResidencyLevel ResidencyLadder::level_of() const {
    // A model without dense weights reaches L1 with its experts shed and stays there: it has nothing to shed at L2.
    if (total_.weights > 0 && weights_shed_ == total_.weights && experts_shed_ == total_.experts)
        return ResidencyLevel::L3KvOnly;
    if (weights_shed_ > 0) return ResidencyLevel::L2LayerShed;
    if (experts_shed_ > 0) return ResidencyLevel::L1ExpertShed;
    return ResidencyLevel::L0Hot;
}

uint64_t ResidencyLadder::shed_class(uint64_t bytes, std::function<uint64_t(uint64_t)>& sink, uint64_t& resident,
                                      uint64_t& shed) {
    const uint64_t want = std::min(bytes, resident);
    if (want < kShedGranuleBytes || !sink) return 0;
    const uint64_t moved = std::min(want, granule_down(sink(want)));
    resident -= moved;
    shed += moved;
    return moved;
}

uint64_t ResidencyLadder::map_class(uint64_t bytes, std::function<uint64_t(uint64_t)>& sink, uint64_t& resident,
                                    uint64_t& shed) {
    const uint64_t want = std::min(bytes, shed);
    if (want < kShedGranuleBytes || !sink) return 0;
    const uint64_t moved = std::min(want, granule_down(sink(want)));
    resident += moved;
    shed -= moved;
    return moved;
}

ResidencyMove ResidencyLadder::lend(uint64_t bytes) {
    ResidencyMove move;
    move.from = level_of();
    move.requested = std::min(granule_up(bytes), resident_.cache + resident_.experts + resident_.weights);
    uint64_t left = move.requested;
    uint64_t trimmed = 0;   // the cache is rebuilt on use: its bytes are not a reclaimable slab
    move.cache = shed_class(left, sink_.trim_cache, resident_.cache, trimmed);
    left -= move.cache;
    if (left > 0) move.experts = shed_class(left, sink_.drop_experts, resident_.experts, experts_shed_);
    left -= move.experts;
    if (left > 0) move.weights = shed_class(left, sink_.drop_weights, resident_.weights, weights_shed_);
    move.to = level_of();
    return move;
}

ResidencyMove ResidencyLadder::reclaim(uint64_t bytes) {
    ResidencyMove move;
    move.from = level_of();
    uint64_t left = std::min(granule_up(bytes), weights_shed_ + experts_shed_);
    move.requested = left;
    move.weights = map_class(left, sink_.map_weights, resident_.weights, weights_shed_);
    left -= move.weights;
    if (left > 0) move.experts = map_class(left, sink_.map_experts, resident_.experts, experts_shed_);
    move.to = level_of();
    return move;
}

ResidencyMove ResidencyLadder::trim_cache(uint64_t bytes) {
    ResidencyMove move;
    move.from = level_of();
    move.requested = std::min(granule_up(bytes), resident_.cache);
    uint64_t trimmed = 0;
    if (move.requested > 0) move.cache = shed_class(move.requested, sink_.trim_cache, resident_.cache, trimmed);
    move.to = level_of();
    return move;
}

ResidencyInventory ResidencyLadder::inventory() const {
    ResidencyInventory inv;
    inv.level = level_of();
    inv.weights = resident_.weights;
    inv.experts = resident_.experts;
    inv.kv = resident_.kv;
    inv.cache = resident_.cache;
    inv.weights_total = total_.weights;
    inv.experts_total = total_.experts;
    inv.cache_total = total_.cache;
    inv.weights_shed = weights_shed_;
    inv.experts_shed = experts_shed_;
    return inv;
}

}  // namespace moengine::core
