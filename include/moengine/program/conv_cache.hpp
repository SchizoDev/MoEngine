// include/moengine/program/conv_cache.hpp - the conversation cache's retention policy: which checkpoint
// leaves when the cache is over its slot budget.
//
// The cache holds conversation checkpoints: snapshots of the running state (the GDN recurrence, the PLE
// history, the QSA indexer tails - `ConvCheckpoint` in src/program/serve/state.hpp) that a request resumes its prompt
// from instead of reading those tokens again.  The request path keeps only the checkpoints whose tokens
// are a prefix of the current prompt - any other checkpoint's positional cells have been overwritten,
// because the KV cache is one arena that holds one branch of history at a time - so at any moment the
// retained checkpoints are a CHAIN: sorted by length, each a prefix of the next.  That is a radix cache's
// tree collapsed onto the one branch of history the session can hold.
//
// The chain's root is therefore the deepest point every request so far has shared - in practice the end
// of the system prompt, which every new chat of the same client mounts through - and it is exactly the
// node a radix cache keeps alive while its leaves rotate.  First-in-first-out kept it only by accident of
// being first: after `prompt_cache` newer checkpoints it was gone, and the next chat read the whole
// prefix again at prefill speed.  So:
//
//   * the root is PINNED: dropping it frees one slot's ~118 MB and costs every future conversation that
//     shares the prefix a full re-read of it;
//   * every other slot rotates by least recent use.  A checkpoint's stamp advances when it is created,
//     when a new checkpoint lands on its length, and when a request mounts through it.
//
// With a budget below two slots there is no room to keep root and leaf apart, so the pin switches off and
// the oldest checkpoint leaves - the previous behaviour, one slot = the newest point only.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace moengine::program::conv_cache {

/// The index in `stamps` of the chain item to drop once the chain holds more than `cap` items.  `stamps`
/// are the items' last-use stamps; the caller owns the chain and erases the returned index.  Pure and
/// deterministic so conv_cache_test.cpp can walk the scenarios by hand.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap) {
    if (cap < 2 || n < 2) return 0;   // no room for root and leaf: the pin is off, the oldest leaves
    size_t v = 1;                     // the root (0) is pinned; least recent use among the rest
    for (size_t i = 2; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

/// The most checkpoints the chains can hold together: `prompt_cache` in the solo chain and in a batch slot's request, two
/// in every other slot (`slots` 0: the solo chain alone).
/// The checkpoints every chain of a server holds together (the solo session's and every batch slot's) under a pool of
/// `pool_bytes`: as many as it fits past the one a save fills before the least recently used leaves, and no more than
/// the chains can hold (`prompt_cache` in the solo chain and in a batch slot's request, two in every other slot; `slots`
/// 0: the solo chain alone).  A checkpoint with no bytes takes nothing from the pool.  0: the pool fits fewer than two.
inline size_t pool_most(int64_t prompt_cache, int64_t slots) {
    if (prompt_cache <= 0) return 0;
    return (size_t) (slots > 0 ? 2 * (uint64_t) prompt_cache + 2 * (uint64_t) slots : (uint64_t) prompt_cache);
}
inline size_t pool_checkpoints(uint64_t pool_bytes, uint64_t checkpoint_bytes, int64_t prompt_cache, int64_t slots) {
    if (prompt_cache <= 0) return 0;
    const uint64_t most = pool_most(prompt_cache, slots);
    if (checkpoint_bytes == 0) return (size_t) most;
    const uint64_t fit = pool_bytes / checkpoint_bytes;
    return fit < 2 ? 0 : (size_t) std::min(fit - 1, most);
}

/// The checkpoint to drop once the chains hold more than the pool: `chains[c]` are chain c's stamps, its root first.
/// The least recently used one that is no chain's root; a root (a head other chats share) only when nothing else is
/// left.  {chains.size(), 0} when every chain is empty.
inline std::pair<size_t, size_t> pool_victim(const std::vector<std::vector<uint64_t>>& chains) {
    size_t vc = chains.size(), vi = 0;
    bool v_root = true;
    for (size_t c = 0; c < chains.size(); ++c)
        for (size_t i = 0; i < chains[c].size(); ++i) {
            const bool root = i == 0;
            if (vc == chains.size() || (v_root && !root) || (v_root == root && chains[c][i] < chains[vc][vi])) {
                vc = c;
                vi = i;
                v_root = root;
            }
        }
    return {vc, vi};
}

/// One chain's deepest checkpoint for prefix-tree branch grouping.  `active` is true when some of the chain's KV
/// blocks are still cached in the radix tree; `ids[0..n)` are its deepest checkpoint's tokens.
struct BranchPath {
    bool active = false;
    const int32_t* ids = nullptr;
    size_t n = 0;
};

/// Labels active chains with prefix-tree branch ids (1..branches), 0 for an inactive chain or one with no tokens.
/// Two chain paths lie on one branch when one's deepest tokens extend the other's (a prefix relation); paths that
/// diverge even after a shared head are distinct branches.  When a shorter path is an ancestor of two diverging
/// paths, it joins the first one; the pool treats it as an intermediate checkpoint on that branch either way.
inline std::vector<uint64_t> assign_branch_ids(const std::vector<BranchPath>& paths) {
    struct Rep {
        uint64_t id = 0;
        const int32_t* ids = nullptr;
        size_t n = 0;
    };
    std::vector<Rep> reps;
    std::vector<uint64_t> out(paths.size(), 0);
    for (size_t c = 0; c < paths.size(); ++c) {
        const BranchPath& p = paths[c];
        if (!p.active || p.ids == nullptr || p.n == 0) continue;
        uint64_t id = 0;
        for (Rep& r : reps) {
            const size_t common = p.n < r.n ? p.n : r.n;
            if (std::memcmp(p.ids, r.ids, common * sizeof(int32_t)) != 0) continue;
            id = r.id;
            if (p.n > r.n) {   // the longer path is the branch's current representative
                r.ids = p.ids;
                r.n = p.n;
            }
            break;
        }
        if (id == 0) {
            id = (uint64_t) reps.size() + 1;
            reps.push_back({id, p.ids, p.n});
        }
        out[c] = id;
    }
    return out;
}

/// One checkpoint as the branch-aware pool policy sees it.  `branch` is the prefix-tree branch id from
/// assign_branch_ids (0: its branch's KV is no longer cached, so it gets no branch protection).
struct PoolEntry {
    uint64_t used = 0;    ///< LRU stamp
    int64_t depth = 0;    ///< tokens the checkpoint covers
    uint64_t branch = 0;  ///< active prefix-tree branch, or 0
};

/// The checkpoint to drop once the shared pool is over budget: the least recently used intermediate checkpoint
/// (non-root, not the deepest checkpoint of an active prefix-tree branch) from any chain; only when no intermediate
/// is left, the least recently used branch-deepest checkpoint; a chain root (a shared head) only when nothing else
/// is left.  Among checkpoints at a branch's deepest depth, one (the most recently used copy) is protected and any
/// duplicates are intermediates.  {chains.size(), 0} when every chain is empty.
inline std::pair<size_t, size_t> pool_victim_branch_aware(
    const std::vector<std::vector<PoolEntry>>& chains) {
    struct BranchRep {
        uint64_t branch = 0;
        int64_t depth = -1;
        uint64_t used = 0;
        size_t chain = 0, at = 0;
    };
    std::vector<BranchRep> reps;
    for (size_t c = 0; c < chains.size(); ++c) {
        for (size_t i = 0; i < chains[c].size(); ++i) {
            const PoolEntry& e = chains[c][i];
            if (e.branch == 0) continue;
            BranchRep* rep = nullptr;
            for (BranchRep& r : reps)
                if (r.branch == e.branch) {
                    rep = &r;
                    break;
                }
            if (rep == nullptr) {
                reps.push_back({e.branch, e.depth, e.used, c, i});
                continue;
            }
            if (e.depth > rep->depth || (e.depth == rep->depth && e.used > rep->used)) {
                rep->depth = e.depth;
                rep->used = e.used;
                rep->chain = c;
                rep->at = i;
            }
        }
    }
    const auto is_protected = [&](size_t c, size_t i) {
        for (const BranchRep& r : reps)
            if (r.chain == c && r.at == i) return true;
        return false;
    };
    // 0: intermediate non-root, 1: each active branch's deepest checkpoint, 2: chain roots.
    for (int tier = 0; tier < 3; ++tier) {
        size_t vc = chains.size(), vi = 0;
        uint64_t best = 0;
        bool found = false;
        for (size_t c = 0; c < chains.size(); ++c) {
            for (size_t i = 0; i < chains[c].size(); ++i) {
                const int t = i == 0 ? 2 : is_protected(c, i) ? 1 : 0;
                if (t != tier) continue;
                if (!found || chains[c][i].used < best) {
                    found = true;
                    best = chains[c][i].used;
                    vc = c;
                    vi = i;
                }
            }
        }
        if (found) return {vc, vi};
    }
    return {chains.size(), 0};
}

}  // namespace moengine::program::conv_cache
