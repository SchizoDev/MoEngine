// tests/models/qwen4exp/correctness_test.cpp - host-only regressions for the post-v0.6.2 correctness backports:
//   * #1540: the hyper-connection read that ends a MoE half sums the combine's inputs (w, slot_dev, Dm, shared, sg)
//     while it writes the row scales (grs) and the normed rows' BF16 image (xn16); the writes must not alias them.
//     The old in-region offsets overlap; the fixed placement (grs outside the region, xn16 past the MoE set) does not.
//   * #1566: a batch window chooses its graph after making room for its row count's graphs; the room can evict
//     experts and flip the choice from the zero-doorbell graph to the doorbell one, which is then roomed in turn.
#include "models/qwen4exp/prefill/layout_overlap.hpp"
#include "models/qwen4exp/decode/verify/batch_room.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace layout = moengine::prefill::detail;
namespace verify_detail = moengine::core::verify_detail;

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++g_fail;
}

// The carve's allocation padding: bytes plus the 256-byte alignment and 256-byte guard each `take` adds.
size_t take_bytes(size_t n, size_t elem) { return ((n * elem + 256 + 255) & ~size_t{255}); }

}  // namespace

int main() {
    std::printf("qwen4exp_correctness_test\n");

    // ---- layout spans
    check(layout::layout_span(nullptr, 4096).begin == 0 && layout::layout_span(nullptr, 4096).end == 0,
          "a null buffer is an empty span");
    check(!layout::layout_spans_overlap(layout::layout_span((const void*) 0x1000, 16),
                                        layout::layout_span((const void*) 0x1010, 16)),
          "adjacent spans do not overlap");
    check(layout::layout_spans_overlap(layout::layout_span((const void*) 0x1000, 17),
                                       layout::layout_span((const void*) 0x1010, 16)),
          "a one-byte overlap is caught");
    check(!layout::layout_spans_overlap(layout::layout_span((const void*) 0x1000, 0),
                                        layout::layout_span((const void*) 0x1000, 16)),
          "an empty span overlaps nothing");

    // ---- #1540: the hc read's writes against the MoE combine's inputs
    const size_t T = 2048, N = 2048, D = 4 * N, K = 8, HC = 4, LR = 320, NE = 512;
    // The MoE set's allocation sequence (prefill/layout.cpp `carve`): logits, ids, slots, src, then the buffers the
    // combine reads (w, slot_dev, Dm, shared, sg) among the routing/Dm rows.  Only their offsets matter here.
    size_t at = 0;
    at += take_bytes(T * NE, sizeof(float));   // logits
    const size_t off_w = at; at += take_bytes(T * K, sizeof(float));
    at += take_bytes(T * K, sizeof(int32_t));   // ids
    const size_t off_slot = at; at += take_bytes(T * K, sizeof(int32_t));
    at += take_bytes(T * K, sizeof(int32_t));   // src
    const size_t off_dm = at; at += take_bytes(T * K * N, sizeof(float));
    const size_t off_shared = at; at += take_bytes(T * N, sizeof(float));
    const size_t off_sg = at; at += take_bytes(T, sizeof(float));
    const size_t moe_bytes = at;
    const size_t region = moe_bytes;   // here the MoE set is the largest set, as on the Qwen4 pack
    const size_t xn16_bytes = take_bytes(T * D, sizeof(uint16_t));
    const size_t total = region + xn16_bytes + take_bytes(T * HC, sizeof(float)) + 1024;
    std::vector<uint8_t> memory(total);
    uint8_t* base = memory.data();
    const void* const w = base + off_w;
    const void* const slot = base + off_slot;
    const void* const dm = base + off_dm;
    const void* const shared = base + off_shared;
    const void* const sg = base + off_sg;

    // fixed layout: the row scales sit outside the region beside inj; xn16 starts past the MoE set
    const void* const grs_ok = base + region + xn16_bytes;
    const void* const xn16_ok = base + moe_bytes;
    check(!layout::hc_read_writes_alias_combine(grs_ok, xn16_ok, w, slot, dm, shared, sg, T, HC, D, N, K),
          "the fixed hc placement clears every MoE combine input");
    check(!layout::hc_read_writes_alias_combine(grs_ok, xn16_ok, w, slot, dm, shared, sg, T, HC, D, N, K) &&
              !layout::layout_spans_overlap(layout::layout_span(xn16_ok, T * D * sizeof(uint16_t)),
                                            layout::layout_span(dm, T * K * N * sizeof(float))),
          "the normed rows' image starts after the MoE set");

    // pre-fix layout: gated, lo, lo16, then xn16 and grs inside the region at its start, overlapping the MoE set
    size_t old = 0;
    old += take_bytes(T * D, sizeof(float));       // gated
    old += take_bytes(T * LR, sizeof(float));      // lo
    old += take_bytes(T * LR, sizeof(uint16_t));   // lo16
    const void* const xn16_old = base + old;
    old += take_bytes(T * D, sizeof(uint16_t));    // xn16
    const void* const grs_old = base + old;        // grs
    check(layout::hc_read_writes_alias_combine(grs_old, xn16_old, w, slot, dm, shared, sg, T, HC, D, N, K),
          "the pre-fix in-region placement aliases the combine inputs");

    // either write alone inside the MoE set is caught
    check(layout::hc_read_writes_alias_combine(base + off_w, xn16_ok, w, slot, dm, shared, sg, T, HC, D, N, K),
          "row scales over the router weights are caught");
    check(layout::hc_read_writes_alias_combine(grs_ok, base + off_shared, w, slot, dm, shared, sg, T, HC, D, N, K),
          "the BF16 image over the shared expert's rows is caught");
    check(!layout::hc_read_writes_alias_combine(nullptr, nullptr, w, slot, dm, shared, sg, T, HC, D, N, K),
          "a failed carve reports no spurious alias");

    // ---- #1566: batch graph choice after the room is made
    {
        bool resident = true;              // all experts resident: zero-doorbell graph (key 0)
        int selected = 0;
        std::map<int, bool> graphs;        // captured graphs by key; the doorbell variant is key 1
        int refreshes = 0, rooms = 0;
        std::string err = "stale error";
        const auto refresh = [&] { ++refreshes; selected = resident ? 0 : 1; };
        const auto present = [&] { return graphs[selected]; };
        const auto make_room = [&](std::string& e) {
            ++rooms;
            if (rooms == 1) resident = false;   // making room evicts experts: the choice becomes the doorbell graph
            e = rooms == 1 ? "" : e;
            return true;
        };
        const auto evict = [&] { return false; };
        // first call: room evicts; second call: refresh sees the doorbell graph and rooms it in turn
        const bool ok1 = verify_detail::ensure_batch_graph_room(true, refresh, present, make_room, evict, err);
        const int after_first = selected;
        const bool ok2 = verify_detail::ensure_batch_graph_room(true, refresh, present, make_room, evict, err);
        check(ok1 && ok2, "room is made for both graph variants");
        check(refreshes == 2 && after_first == 0 && selected == 1,
              "the graph choice is refreshed before each presence check");
        check(rooms == 2, "room is made again when the choice turns to the doorbell graph");
        graphs[selected] = true;   // the window captures the chosen graph
        const bool ok3 = verify_detail::ensure_batch_graph_room(true, refresh, present, make_room, evict, err);
        check(ok3 && rooms == 2 && refreshes == 3, "a captured graph needs no further room");
    }
    {
        // room unavailable: no make_room/evict, refresh still runs
        int refreshes = 0;
        std::string err;
        const bool ok = verify_detail::ensure_batch_graph_room(
            false, [&] { ++refreshes; }, [] { return false; }, [](std::string&) { return false; }, [] { return false; },
            err);
        check(ok && refreshes == 1, "no room needed when the graph room hook is absent");
    }
    {
        // make_room fails: err clears and the oldest graph is evicted; its refusal propagates
        bool cleared = false;
        std::string err = "out of memory";
        const bool evicted = verify_detail::ensure_batch_graph_room(
            true, [] {}, [] { return false; }, [](std::string&) { return false; },
            [&] {
                cleared = err.empty();
                return true;
            },
            err);
        check(evicted && cleared, "a failed room clears err and evicts a graph");
        std::string err2 = "out of memory";
        const bool none = verify_detail::ensure_batch_graph_room(
            true, [] {}, [] { return false; }, [](std::string&) { return false; }, [&] { return false; }, err2);
        check(!none && err2.empty(), "with no graph to evict the window is refused after clearing err");
        std::string err3 = "stale";
        const bool existing = verify_detail::ensure_batch_graph_room(
            true, [] {}, [] { return true; }, [](std::string&) { return false; }, [] { return false; }, err3);
        check(existing && err3 == "stale", "an existing graph needs no room and leaves err alone");
    }

    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
