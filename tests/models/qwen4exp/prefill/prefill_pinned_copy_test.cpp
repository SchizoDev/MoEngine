#include "models/qwen4exp/prefill/stream_copy.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

using moengine::prefill::detail::CoalesceRun;
using moengine::prefill::detail::PinnedCopyDecision;
using moengine::prefill::detail::StreamEntry;
using moengine::prefill::detail::pinned_run;

namespace {

struct Routing {
    Routing(int64_t recorded_layer, int32_t ready_layer, bool completes_on_wait = false)
        : recorded(recorded_layer), ready(ready_layer), ready_after_wait(completes_on_wait) {}

    int64_t recorded;
    int32_t ready;
    bool ready_after_wait;
    const uint32_t counts[2] = {0, 7};
    std::string calls;

    bool skip(PinnedCopyDecision& decision, const StreamEntry& entry, bool snapshot, bool slot_live) {
        calls.clear();
        return decision.skip(entry, snapshot, slot_live,
            [&] {
                calls += 'W';
                if (ready_after_wait) ready = entry.l;
            },
            [&] {
                calls += 'R';
                return recorded;
            },
            [&](int32_t layer) -> const uint32_t* {
                calls += 'Q';
                return ready == layer ? counts : nullptr;
            });
    }
};

}  // namespace

int main() {
    constexpr int32_t layer = 4;
    const uint8_t blob = 0;
    const StreamEntry cold{layer, 0, &blob, -1, nullptr};
    const StreamEntry hot{layer, 1, &blob, -1, nullptr};
    const StreamEntry next_layer{layer + 1, 0, &blob, -1, nullptr};
    const StreamEntry staged{layer, 0, &blob, 0, nullptr};
    const StreamEntry peer{layer, 0, nullptr, -1, &blob};
    int failures = 0;
    auto check = [&](const char* name, PinnedCopyDecision& decision, Routing& routing,
                     const StreamEntry& entry, bool snapshot, bool slot_live,
                     bool expected_skip, std::string_view expected_calls) {
        const bool skip = routing.skip(decision, entry, snapshot, slot_live);
        if (skip == expected_skip && routing.calls == expected_calls) {
            std::printf("PASS %s\n", name);
        } else {
            std::printf("FAIL %s: skip=%d, calls='%s'; expected skip=%d, calls='%.*s'\n",
                        name, skip, routing.calls.c_str(), expected_skip,
                        (int) expected_calls.size(), expected_calls.data());
            ++failures;
        }
    };

    PinnedCopyDecision reused;
    Routing finishes_during_wait{layer, -1, true};
    check("reused slot, cold route completes during wait", reused, finishes_during_wait, cold, true, true, true, "WRQ");

    PinnedCopyDecision hot_decision;
    Routing complete{layer, layer};
    check("reused slot, hot route", hot_decision, complete, hot, true, true, false, "WRQ");

    PinnedCopyDecision pending_decision;
    Routing pending{layer, -1};
    check("recorded route still pending after wait", pending_decision, pending, cold, true, true, false, "WRQ");

    PinnedCopyDecision fresh;
    check("fresh slot, ready cold route", fresh, complete, cold, true, false, true, "RQ");
    check("reuse same-layer counts without another wait or query", fresh, complete, cold, true, true, true, "");
    check("discard previous layer's counts on slot reuse", fresh, complete, next_layer, true, true, false, "WR");

    PinnedCopyDecision bypass;
    check("missing route snapshot", bypass, complete, cold, false, true, false, "");
    check("staged copy bypasses route probing", bypass, complete, staged, true, true, false, "");
    check("peer copy bypasses route probing", bypass, complete, peer, true, true, false, "");

    constexpr size_t kBytes = 100;
    std::vector<uint8_t> src_storage(16384), dev_storage(16384);
    uint8_t* src = src_storage.data();
    uint8_t* dev = dev_storage.data();
    auto no_skip = [](size_t) { return false; };
    auto expect_run = [&](const char* name, const CoalesceRun& got, size_t n, intptr_t sp, intptr_t dp) {
        const bool ok = got.n == n && (n == 1 || (got.src_pitch == sp && got.dst_pitch == dp));
        if (ok) {
            std::printf("PASS %s\n", name);
        } else {
            std::printf("FAIL %s: n=%zu src_pitch=%lld dst_pitch=%lld; expected n=%zu src_pitch=%lld dst_pitch=%lld\n",
                        name, got.n, (long long) got.src_pitch, (long long) got.dst_pitch, n, (long long) sp,
                        (long long) dp);
            ++failures;
        }
    };

    {
        const StreamEntry seq[] = {
            {layer, 0, src + 0 * kBytes, -1, nullptr},
            {layer, 1, src + 1 * kBytes, -1, nullptr},
            {layer, 2, src + 2 * kBytes, -1, nullptr},
            {layer, 3, src + 3 * kBytes, -1, nullptr},
        };
        const uint8_t* stage[] = {dev + 0 * kBytes, dev + 1 * kBytes, dev + 2 * kBytes, dev + 3 * kBytes};
        expect_run("pinned_run uniform arena pitch",
                   pinned_run(seq, 0, kBytes, 0, 8, 4, stage, no_skip), 4, kBytes, kBytes);
    }
    {
        const StreamEntry seq[] = {
            {layer, 0, src + 0 * 4096, -1, nullptr},
            {layer, 1, src + 1 * 4096, -1, nullptr},
            {layer, 2, src + 2 * 4096, -1, nullptr},
        };
        const uint8_t* stage[] = {dev + 0 * kBytes, dev + 1 * kBytes, dev + 2 * kBytes};
        expect_run("pinned_run page-aligned complement pitch",
                   pinned_run(seq, 0, kBytes, 0, 8, 3, stage, no_skip), 3, 4096, kBytes);
    }
    {
        const StreamEntry seq[] = {
            {layer, 0, src + 0 * kBytes, -1, nullptr},
            {layer, 1, src + 1 * kBytes, -1, nullptr},
            {layer, 3, src + 3 * kBytes, -1, nullptr},
            {layer, 4, src + 4 * kBytes, -1, nullptr},
        };
        const uint8_t* stage[] = {dev + 0 * kBytes, dev + 1 * kBytes, dev + 2 * kBytes, dev + 3 * kBytes};
        expect_run("pinned_run source gap breaks",
                   pinned_run(seq, 0, kBytes, 0, 8, 4, stage, no_skip), 2, kBytes, kBytes);
    }
    {
        const StreamEntry seq[] = {
            {layer, 0, src + 0 * kBytes, -1, nullptr},
            {layer, 1, src + 1 * kBytes, -1, nullptr},
            {layer, 2, src + 2 * kBytes, 0, nullptr},
            {layer, 3, src + 3 * kBytes, -1, nullptr},
        };
        const uint8_t* stage[] = {dev + 0 * kBytes, dev + 1 * kBytes, dev + 2 * kBytes, dev + 3 * kBytes};
        expect_run("pinned_run stager job breaks",
                   pinned_run(seq, 0, kBytes, 0, 8, 4, stage, no_skip), 2, kBytes, kBytes);
    }
    {
        const StreamEntry seq[] = {
            {layer, 0, src + 0 * kBytes, -1, nullptr},
            {layer, 1, src + 1 * kBytes, -1, nullptr},
            {layer, 2, nullptr, -1, src + 2 * kBytes},
            {layer, 3, src + 3 * kBytes, -1, nullptr},
        };
        const uint8_t* stage[] = {dev + 0 * kBytes, dev + 1 * kBytes, dev + 2 * kBytes, dev + 3 * kBytes};
        expect_run("pinned_run peer copy breaks",
                   pinned_run(seq, 0, kBytes, 0, 8, 4, stage, no_skip), 2, kBytes, kBytes);
    }
    {
        const StreamEntry seq[] = {
            {layer, 0, src + 0 * kBytes, -1, nullptr},
            {layer, 1, src + 1 * kBytes, -1, nullptr},
            {layer, 2, src + 2 * kBytes, -1, nullptr},
            {layer, 3, src + 3 * kBytes, -1, nullptr},
        };
        const uint8_t* stage[] = {dev + 0 * kBytes, dev + 1 * kBytes, dev + 2 * kBytes, dev + 3 * kBytes};
        expect_run("pinned_run skipped entry breaks",
                   pinned_run(seq, 0, kBytes, 0, 8, 4, stage, [](size_t j) { return j == 2; }), 2, kBytes, kBytes);
        expect_run("pinned_run skipped first entry",
                   pinned_run(seq, 0, kBytes, 0, 8, 4, stage, [](size_t j) { return j == 0; }), 1, 0, 0);
    }
    {
        const StreamEntry seq[] = {
            {layer, 0, src + 0 * kBytes, -1, nullptr},
            {layer, 1, src + 1 * kBytes, -1, nullptr},
            {layer + 1, 0, src + 2 * kBytes, -1, nullptr},
            {layer, 2, src + 3 * kBytes, -1, nullptr},
        };
        const uint8_t* stage[] = {dev + 0 * kBytes, dev + 1 * kBytes, dev + 2 * kBytes, dev + 3 * kBytes};
        expect_run("pinned_run layer change breaks",
                   pinned_run(seq, 0, kBytes, 0, 8, 4, stage, no_skip), 2, kBytes, kBytes);
    }
    {
        const StreamEntry seq[] = {
            {layer, 0, src + 0 * kBytes, -1, nullptr},
            {layer, 1, src + 1 * kBytes, -1, nullptr},
            {layer, 2, src + 2 * kBytes, -1, nullptr},
            {layer, 3, src + 3 * kBytes, -1, nullptr},
        };
        const uint8_t* stage[] = {dev + 0 * kBytes, dev + 1 * kBytes, dev + 2 * kBytes, dev + 3 * kBytes};
        expect_run("pinned_run stops before ring wrap",
                   pinned_run(seq, 0, kBytes, 2, 4, 4, stage, no_skip), 2, kBytes, kBytes);
        expect_run("pinned_run last ring slot does not wrap",
                   pinned_run(seq, 0, kBytes, 3, 4, 4, stage, no_skip), 1, 0, 0);
        expect_run("pinned_run full ring without wrap",
                   pinned_run(seq, 0, kBytes, 0, 4, 4, stage, no_skip), 4, kBytes, kBytes);
    }
    {
        const StreamEntry seq[] = {
            {layer, 0, src + 0 * kBytes, -1, nullptr},
            {layer, 1, src + 1 * kBytes, -1, nullptr},
            {layer, 2, src + 2 * kBytes, -1, nullptr},
            {layer, 3, src + 3 * kBytes, -1, nullptr},
        };
        const uint8_t* stage[] = {dev + 0 * kBytes, dev + 1 * kBytes, dev + 2 * kBytes, dev + 3 * kBytes};
        expect_run("pinned_run avail clamps run",
                   pinned_run(seq, 0, kBytes, 0, 8, 2, stage, no_skip), 2, kBytes, kBytes);
        expect_run("pinned_run avail one is single",
                   pinned_run(seq, 0, kBytes, 0, 8, 1, stage, no_skip), 1, 0, 0);
    }
    {
        const StreamEntry seq[] = {
            {layer, 0, src + 0 * kBytes, -1, nullptr},
            {layer, 1, src + 1 * kBytes, -1, nullptr},
            {layer, 2, src + 2 * kBytes, -1, nullptr},
        };
        const uint8_t* stage[] = {dev + 0, dev + 256, dev + 512};
        expect_run("pinned_run uniform non-contiguous stage_dev",
                   pinned_run(seq, 0, kBytes, 0, 8, 3, stage, no_skip), 3, kBytes, 256);
        const uint8_t* uneven[] = {dev + 0, dev + 256, dev + 600};
        expect_run("pinned_run uneven stage_dev breaks",
                   pinned_run(seq, 0, kBytes, 0, 8, 3, uneven, no_skip), 2, kBytes, 256);
    }
    {
        const StreamEntry seq[] = {
            {layer, 0, src + 3 * kBytes, -1, nullptr},
            {layer, 1, src + 2 * kBytes, -1, nullptr},
            {layer, 2, src + 1 * kBytes, -1, nullptr},
            {layer, 3, src + 0 * kBytes, -1, nullptr},
        };
        const uint8_t* stage[] = {dev + 0 * kBytes, dev + 1 * kBytes, dev + 2 * kBytes, dev + 3 * kBytes};
        expect_run("pinned_run reversed address order is single",
                   pinned_run(seq, 0, kBytes, 0, 8, 4, stage, no_skip), 1, 0, 0);
    }
    {
        const StreamEntry seq[] = {
            {layer, 0, src + 0, -1, nullptr},
            {layer, 1, src + 50, -1, nullptr},
        };
        const uint8_t* stage[] = {dev + 0, dev + kBytes};
        expect_run("pinned_run source pitch below bytes is single",
                   pinned_run(seq, 0, kBytes, 0, 8, 2, stage, no_skip), 1, 0, 0);
    }
    return failures != 0;
}
