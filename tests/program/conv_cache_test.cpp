// tests/program/conv_cache_test.cpp - the conversation cache's retention policy: the shared root survives,
// the leaves rotate by least recent use.
//
// The scenarios, in the serve loop's terms (src/program/serve): checkpoints are a prefix chain - stamps[0] is
// the root, the deepest point every request so far has shared (the end of the system prompt, in practice).
// A stamp advances on creation, when a new checkpoint lands on an existing length, and when a request
// mounts through the checkpoint.
//
//   1. one conversation over its budget: the oldest leaf leaves - with fresh stamps in creation order this
//      is exactly the previous first-in-first-out behaviour;
//   2. the root survives arbitrarily many newer checkpoints however old its stamp is;
//   3. a mount advances a checkpoint's stamp and the rotation then takes a different leaf;
//   4. a one-slot budget has no room for root and leaf, so the pin is off and the oldest leaves (the
//      newest point stays, as before);
//   5. the policy is pure: the same stamps, the same victim;
//   6. a pool shared by every chain: sized by its bytes, never past what the chains can hold, and its victim the least
//      recently used checkpoint across the chains, a chain's root only when nothing else is left;
//   7. branch-aware pool eviction: the deepest checkpoint on each distinct active prefix-tree branch is protected
//      until intermediate checkpoints on every branch are gone, with LRU among branch-deepest as the last resort.
#include "moengine/program/conv_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using moengine::program::conv_cache::assign_branch_ids;
using moengine::program::conv_cache::BranchPath;
using moengine::program::conv_cache::eviction_victim;
using moengine::program::conv_cache::PoolEntry;
using moengine::program::conv_cache::pool_checkpoints;
using moengine::program::conv_cache::pool_victim;
using moengine::program::conv_cache::pool_victim_branch_aware;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int run_conv_cache_test() {
    std::printf("conv_cache_test\n");
    {
        const std::vector<uint64_t> stamps = {1, 2, 3, 4, 5, 6, 7};   // chat A: root + six turns, one over
        check(eviction_victim(stamps.data(), stamps.size(), 6) == 1,
              "over budget with fresh stamps: the oldest leaf leaves (the FIFO it was)");
    }
    {
        // chat B mounts through the root long after it was created; its stamp stays ancient
        const std::vector<uint64_t> stamps = {1, 100, 101, 102, 103, 104, 105};
        const size_t v = eviction_victim(stamps.data(), stamps.size(), 6);
        check(v == 1, "the root's stale stamp never makes it the victim");
        check(v != 0, "the root - the shared prefix - is never the victim");
    }
    {
        // the same chain after mounting checkpoint 1: its stamp jumps, the rotation moves to the next leaf
        const std::vector<uint64_t> stamped = {1, 8, 3, 4, 5, 6, 7};
        check(eviction_victim(stamped.data(), stamped.size(), 6) == 2,
              "after a mount, the rotation takes the next least recently used leaf");
    }
    {
        const std::vector<uint64_t> stamps = {1, 90, 91, 92};
        check(eviction_victim(stamps.data(), stamps.size(), 2) == 1,
              "a two-slot budget keeps root + newest and drops the leaf in between");
        check(eviction_victim(stamps.data(), stamps.size(), 1) == 0,
              "a one-slot budget has no pin: the oldest leaves, the newest point stays");
    }
    {
        const std::vector<uint64_t> stamps = {7, 3, 3, 5};
        const size_t a = eviction_victim(stamps.data(), stamps.size(), 4);
        const size_t b = eviction_victim(stamps.data(), stamps.size(), 4);
        check(a == 1 && b == 1, "ties among equally stale leaves: the earlier index, deterministically");
    }
    {
        const uint64_t mib = 1ull << 20;
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 64) == 31, "a 4 GiB pool of 128 MiB checkpoints: 32 fit, one for the save");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 0) == 6, "one chain: never past --prompt-cache");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 2) == 16, "two slots: two chains of --prompt-cache, two per slot");
        check(pool_checkpoints(200 * mib, 128 * mib, 6, 8) == 0, "a pool of fewer than two checkpoints: 0");
        check(pool_checkpoints(0, 0, 6, 4) == 20, "checkpoints of no bytes: the chains' own limit");
        check(pool_checkpoints(4096 * mib, 128 * mib, 0, 4) == 0, "--prompt-cache 0: none");
    }
    {
        const std::vector<std::vector<uint64_t>> chains = {{1, 9, 12}, {}, {2, 5}, {3}};
        const auto v = pool_victim(chains);
        check(v.first == 2 && v.second == 1, "across chains: the least recently used checkpoint that is no root");
        const std::vector<std::vector<uint64_t>> roots = {{4}, {}, {2}, {3}};
        const auto r = pool_victim(roots);
        check(r.first == 2 && r.second == 0, "only roots left: the least recently used root");
        const auto e = pool_victim({{}, {}});
        check(e.first == 2, "every chain empty: none");
    }
    {
        // branch labels: a shorter path on the same chain extends to the same branch; diverging paths are distinct;
        // an inactive chain (its KV blocks are gone from the prefix tree) gets branch 0.
        const std::vector<int32_t> a = {1, 2, 3, 4};
        const std::vector<int32_t> deeper = {1, 2, 3, 4, 5, 6};
        const std::vector<int32_t> divergent = {1, 2, 9, 9};
        const std::vector<int32_t> dead = {7, 7, 7, 7};
        const std::vector<BranchPath> paths = {
            {true, a.data(), a.size()},
            {true, deeper.data(), deeper.size()},
            {false, dead.data(), dead.size()},
            {true, divergent.data(), divergent.size()},
        };
        const std::vector<uint64_t> ids = assign_branch_ids(paths);
        check(ids[0] != 0 && ids[0] == ids[1], "a deeper path on the same chain shares its branch id");
        check(ids[2] == 0, "an inactive prefix-tree chain has no branch protection");
        check(ids[3] != 0 && ids[3] != ids[0], "paths diverging after a shared head are distinct branches");
    }
    {
        // two alternating multi-turn conversations: A sits deep at 200k with only root+deep checkpoints, then B
        // grows through 35 turns (2 checkpoints a turn) inside a 14-checkpoint pool.  A's deepest checkpoint survives
        // while B's intermediate checkpoints rotate out.
        constexpr size_t kCapacity = 14;
        std::vector<std::vector<PoolEntry>> chains(2);
        uint64_t stamp = 1;
        chains[0].push_back({stamp++, 13568, 1});    // A root (shared system prompt)
        chains[0].push_back({stamp++, 200000, 1});   // A deepest recurrent checkpoint
        chains[1].push_back({stamp++, 2000, 2});     // B root
        bool a_deep_survived = true;
        bool b_ends_survived = true;
        for (int turn = 0; turn < 35; ++turn) {
            for (int k = 0; k < 2; ++k) {
                const int64_t depth = 2000 + (int64_t) (turn * 2 + k + 1) * (126000 / 70);
                chains[1].push_back({stamp++, depth, 2});
                for (;;) {
                    size_t total = 0;
                    for (const auto& c : chains) total += c.size();
                    if (total <= kCapacity) break;
                    const auto [c, i] = pool_victim_branch_aware(chains);
                    if (c >= chains.size()) break;
                    if (c == 0 && i == 1) a_deep_survived = false;
                    chains[c].erase(chains[c].begin() + (std::ptrdiff_t) i);
                }
            }
            b_ends_survived = b_ends_survived && chains[1].front().depth == 2000 &&
                              chains[1].back().depth == 2000 + (int64_t) (turn * 2 + 2) * (126000 / 70);
        }
        check(a_deep_survived && chains[0].size() == 2 && chains[0][1].depth == 200000,
              "A keeps its deepest checkpoint through B's turns");
        check(b_ends_survived, "B keeps its root and its growing deepest checkpoint");
        size_t total = 0;
        for (const auto& c : chains) total += c.size();
        check(total == kCapacity, "the pool ends at its capacity with intermediate checkpoints evicted first");
    }
    {
        // more active branches than the pool fits: once every non-root is a branch's deepest checkpoint, fall back
        // to least-recently-used among those deepest checkpoints.
        const std::vector<std::vector<PoolEntry>> branches = {
            {{1, 10, 1}, {2, 100, 1}},
            {{3, 20, 2}, {4, 200, 2}},
            {{5, 30, 3}, {6, 300, 3}},
        };
        check(pool_victim_branch_aware(branches) == std::make_pair<size_t, size_t>(0, 1),
              "with no intermediates, the oldest branch-deepest checkpoint is evicted");
        std::vector<std::vector<PoolEntry>> single_branch = {
            {{1, 10, 1}, {2, 100, 1}, {3, 100, 1}},
            {{4, 20, 2}, {5, 200, 2}},
        };
        const auto dup = pool_victim_branch_aware(single_branch);
        check(dup == std::make_pair<size_t, size_t>(0, 1),
              "a duplicate checkpoint at the same branch depth is evictable before the sole protected copy");
        std::vector<std::vector<PoolEntry>> same_branch = {
            {{1, 10, 1}, {2, 100, 1}},
            {{3, 20, 1}, {4, 200, 1}},
        };
        check(pool_victim_branch_aware(same_branch) == std::make_pair<size_t, size_t>(0, 1),
              "a shallower chain checkpoint on a shared branch is intermediate beside the deeper one");
        const std::vector<std::vector<PoolEntry>> roots = {{{4, 10, 1}}, {{2, 20, 2}}, {{3, 30, 3}}};
        check(pool_victim_branch_aware(roots) == std::make_pair<size_t, size_t>(1, 0),
              "only roots left: the least recently used root is evicted");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
