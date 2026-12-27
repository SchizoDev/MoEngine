#pragma once

// The span invariant `Prefill::layout_fits` checks on the hyper-connection read that ends a MoE half: it sums the
// MoE combine's inputs while it writes the row scales (`grs`) and, past the MoE set, the normed rows' BF16 image
// (`xn16`).  Host-only so the check has a CPU test; the arguments are the layout's counts, not a GPU's.
#include <cstddef>
#include <cstdint>

namespace moengine::prefill::detail {

struct LayoutSpan {
    std::uintptr_t begin = 0, end = 0;
};

inline LayoutSpan layout_span(const void* p, size_t bytes) {
    const std::uintptr_t b = reinterpret_cast<std::uintptr_t>(p);
    return {b, b + (p != nullptr ? bytes : 0)};
}

inline bool layout_spans_overlap(LayoutSpan a, LayoutSpan b) {
    return a.begin < b.end && b.begin < a.end;
}

// True when any written span aliases any read span.  A null pointer is an empty span, so a failed carve does not
// report an overlap (its own `ok` already failed).
inline bool spans_overlap_any(const LayoutSpan* written, size_t n_written, const LayoutSpan* read, size_t n_read) {
    for (size_t i = 0; i < n_written; ++i)
        for (size_t j = 0; j < n_read; ++j)
            if (layout_spans_overlap(written[i], read[j])) return true;
    return false;
}

// The row scales sit outside the region beside the inject logits; the normed rows' BF16 image sits past the MoE set.
// The combine's inputs are all in the MoE set: router weights, slots, Dm, the shared expert's rows and sg.
inline bool hc_read_writes_alias_combine(const void* grs, const void* xn16, const void* w, const void* slot_dev,
                                         const void* dm, const void* shared, const void* sg, size_t T,
                                         size_t HC, size_t D, size_t N, size_t K) {
    const LayoutSpan written[] = {layout_span(grs, T * HC * sizeof(float)),
                                  layout_span(xn16, T * D * sizeof(uint16_t))};
    const LayoutSpan read[] = {layout_span(w, T * K * sizeof(float)),
                               layout_span(slot_dev, T * K * sizeof(int32_t)),
                               layout_span(dm, T * K * N * sizeof(float)),
                               layout_span(shared, T * N * sizeof(float)),
                               layout_span(sg, T * sizeof(float))};
    return spans_overlap_any(written, 2, read, 5);
}

}  // namespace moengine::prefill::detail
