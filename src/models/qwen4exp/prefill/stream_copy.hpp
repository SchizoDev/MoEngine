#pragma once

#include <cstddef>
#include <cstdint>

namespace moengine::prefill::detail {

struct StreamEntry {
    int32_t l, e;
    const uint8_t* blob;
    int job;
    const uint8_t* pdev;
};

struct CoalesceRun {
    size_t n;
    intptr_t src_pitch;
    intptr_t dst_pitch;
};

// The longest run of pinned host blobs from `first` whose addresses and ring slots advance at one pitch each, so
// one cudaMemcpy2DAsync copies them into the ring.  n = 1 when the entry takes the ordinary single-copy path.
template <class Seq, class StageDev, class SkipAt>
inline CoalesceRun pinned_run(const Seq& seq, size_t first, int64_t bytes, int sl0, int ring, size_t avail,
                              StageDev&& stage_dev, SkipAt skip_at) {
    const auto pinned_host = [](const StreamEntry& e) {
        return e.job < 0 && e.pdev == nullptr && e.blob != nullptr;
    };
    if (avail == 0 || sl0 < 0 || sl0 >= ring || !pinned_host(seq[first]) || skip_at(0)) return {1, 0, 0};
    const StreamEntry& e0 = seq[first];
    size_t n = 1;
    intptr_t src_pitch = 0, dst_pitch = 0;
    for (size_t j = 1; j < avail; ++j) {
        if ((size_t) sl0 + j >= (size_t) ring) break;
        const StreamEntry& ej = seq[first + j];
        if (!pinned_host(ej) || ej.l != e0.l) break;
        if (j == 1) {
            src_pitch = (intptr_t) ej.blob - (intptr_t) e0.blob;
            if (src_pitch < (intptr_t) bytes) break;
            dst_pitch = (intptr_t) stage_dev[sl0 + 1] - (intptr_t) stage_dev[sl0];
            if (dst_pitch < (intptr_t) bytes) break;
        } else {
            if ((intptr_t) ej.blob - (intptr_t) seq[first + j - 1].blob != src_pitch) break;
            if ((intptr_t) stage_dev[sl0 + j] - (intptr_t) stage_dev[sl0 + j - 1] != dst_pitch) break;
        }
        if (skip_at(j)) break;
        ++n;
    }
    if (n == 1) return {1, 0, 0};
    return {n, src_pitch, dst_pitch};
}

class PinnedCopyDecision {
public:
    template<class WaitForSlot, class RecordedLayer, class ReadyCounts>
    bool skip(const StreamEntry& entry, bool has_snapshot, bool slot_live,
              WaitForSlot wait_for_slot, RecordedLayer recorded_layer, ReadyCounts ready_counts) {
        if (!has_snapshot || entry.job >= 0 || entry.pdev != nullptr) return false;
        if (layer_ != entry.l) {
            layer_ = entry.l;
            counts_ = nullptr;
        }
        // A reused slot already depends on its previous consumer. Wait there before probing routing.
        if (!counts_ && slot_live) wait_for_slot();
        if (!counts_ && layer_ <= recorded_layer()) counts_ = ready_counts(layer_);
        return counts_ && counts_[entry.e] == 0;
    }

private:
    int32_t layer_ = -1;
    const uint32_t* counts_ = nullptr;
};

}  // namespace moengine::prefill::detail
