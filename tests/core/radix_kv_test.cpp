// tests/core/radix_kv_test.cpp - the shared prefix tree: multi-user system-prompt hits, modifier isolation, DeltaNet
// checkpoint snapping, copy-on-write forks and refcounted LRU eviction (CPU only).
#include "moengine/core/radix_kv.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace moengine::core;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

RadixPages page_set(int32_t& next_page, uint64_t page_bytes = 4096) {
    RadixPages p;
    p.kv.push_back(next_page++);
    p.kv_bytes = page_bytes;
    return p;
}

/// A chain of `n` blocks from seed `seed`: block b hashes the `kBlock` tokens that start at b * kBlock, so two chains
/// with the same seed share every block.
std::vector<TokenBlockHash> chain(int64_t seed, int32_t n) {
    std::vector<TokenBlockHash> out((size_t) n);
    std::vector<int32_t> tokens((size_t) n * 8);
    for (size_t i = 0; i < tokens.size(); ++i)
        tokens[i] = (int32_t) ((uint64_t) (seed * 1315423911ull + i * 2654435761ull) >> 7);
    for (int32_t b = 0; b < n; ++b) out[(size_t) b] = radix_block_hash(&tokens[(size_t) b * 8], 8);
    return out;
}

/// Two chains sharing their first `shared` blocks (the same system prompt) and diverging after them.
std::vector<TokenBlockHash> joined(int64_t head, int32_t shared, int64_t tail, int32_t rest) {
    std::vector<TokenBlockHash> out = chain(head, shared);
    const std::vector<TokenBlockHash> t = chain(tail, rest);
    out.insert(out.end(), t.begin(), t.end());
    return out;
}

std::vector<RadixPages> pages_of(int32_t n, int32_t& next_page) {
    std::vector<RadixPages> out((size_t) n);
    for (RadixPages& p : out) p = page_set(next_page);
    return out;
}

CacheModifierKey steer_key(int32_t id, int32_t alpha_milli) {
    CacheModifierKey k;
    k.steer_id = id;
    k.alpha_milli = alpha_milli;
    k.steer_mode = kSteerProjectOut;
    return k;
}

}  // namespace

int main() {
    const CacheModifierKey base{};
    int32_t next_page = 1;

    // ---- several users' prompts share the system prompt's blocks
    {
        RadixKvTree tree({8, 32});
        const std::vector<TokenBlockHash> a = joined(1, 6, 101, 2);   // system (6) + user A (2)
        const std::vector<TokenBlockHash> b = joined(1, 6, 202, 3);   // system (6) + user B (3)
        const std::vector<RadixPages> pa = pages_of(8, next_page), pb = pages_of(9, next_page);
        const RadixInsert ia = tree.insert(a.data(), 8, base, pa.data());
        check(ia.added == 8 && ia.reused == 0, "the first prompt caches every block");
        const RadixInsert ib = tree.insert(b.data(), 9, base, pb.data());
        check(ib.added == 3 && ib.reused == 6, "the second user reuses the system prompt's six blocks");
        check(tree.longest_prefix(a.data(), 8, base).tokens == 64, "user A's whole prompt hits");
        check(tree.longest_prefix(b.data(), 9, base).tokens == 72, "user B's whole prompt hits");
        const std::vector<TokenBlockHash> stranger = joined(1, 6, 303, 1);
        check(tree.longest_prefix(stranger.data(), 7, base).tokens == 48, "a new user still hits the system prompt");
        const RadixInsert again = tree.insert(a.data(), 8, base, pa.data());
        check(again.added == 0 && again.reused == 8, "a cached chain adopts no pages again");
        const RadixInventory inv = tree.inventory();
        check(inv.blocks == 11 && inv.tokens == 88 && inv.kv_bytes == 11 * 4096, "the tree counts both branches");
    }

    // ---- the same tokens under another modifier never share a block
    {
        RadixKvTree tree({8, 32});
        const std::vector<TokenBlockHash> p = chain(7, 5);
        const std::vector<RadixPages> pages = pages_of(5, next_page);
        check(tree.insert(p.data(), 5, base, pages.data()).added == 5, "the base prompt is cached");
        const CacheModifierKey steered = steer_key(2, 750);
        check(tree.longest_prefix(p.data(), 5, steered).tokens == 0, "a steered request misses the base blocks");
        const RadixInsert si = tree.insert(p.data(), 5, steered, pages.data());
        check(si.added == 5 && si.reused == 0, "the steered prompt caches its own blocks");
        check(tree.longest_prefix(p.data(), 5, base).tokens == 40, "the base request still hits its own blocks");
        check(tree.longest_prefix(p.data(), 5, steered).tokens == 40, "the steered request hits its own blocks");
        CacheModifierKey lora = steered;
        lora.alpha_milli = 500;   // the same vector set at another strength
        check(tree.longest_prefix(p.data(), 5, lora).tokens == 0, "another steering strength misses");
        CacheModifierKey scale = base;
        scale.lora_id = 3;
        scale.lora_milli = 500;
        check(tree.longest_prefix(p.data(), 5, scale).tokens == 0, "a LoRA at another scale misses");
        check(tree.inventory().blocks == 10, "the two modifier variants are separate chains");
    }

    // ---- the longest prefix snaps to the deepest DeltaNet/GDN recurrent checkpoint
    {
        RadixKvTree tree({8, 32});   // one checkpoint every four blocks
        const std::vector<TokenBlockHash> p = chain(9, 10);
        const std::vector<RadixPages> pages = pages_of(10, next_page);
        bool ck[10] = {};
        ck[3] = true;
        ck[7] = true;
        check(tree.insert(p.data(), 10, base, pages.data(), ck).added == 10, "the checkpointed chain is cached");
        const RadixMatch m = tree.longest_prefix(p.data(), 10, base);
        check(m.tokens == 80 && m.resumable_tokens == 64 && m.resumable_blocks == 8,
              "a 10-block hit resumes from the 8-block checkpoint, not the ragged tail");

        RadixKvTree partial({8, 32});
        bool only_first[10] = {};
        only_first[3] = true;
        partial.insert(p.data(), 10, base, pages.data(), only_first);
        check(partial.longest_prefix(p.data(), 10, base).resumable_tokens == 32,
              "a chain whose only checkpoint is at four blocks resumes there");

        RadixKvTree none({8, 32});
        bool no_ck[10] = {};
        none.insert(p.data(), 10, base, pages.data(), no_ck);
        const RadixMatch nm = none.longest_prefix(p.data(), 10, base);
        check(nm.tokens == 80 && nm.resumable_tokens == 0, "a chain with no checkpoint holds KV but no resume point");

        RadixKvTree periodic({8, 32});
        periodic.insert(p.data(), 10, base, pages.data());
        check(periodic.longest_prefix(p.data(), 10, base).resumable_tokens == 64,
              "the default marks every checkpoint boundary the grid defines");
    }

    // ---- a diverging suffix copies on write and a pinned head keeps its pages
    {
        RadixKvTree tree({8, 32});
        const std::vector<TokenBlockHash> head = chain(11, 6);
        const std::vector<RadixPages> hp = pages_of(6, next_page);
        bool ck[6] = {};
        ck[3] = true;
        tree.insert(head.data(), 6, base, hp.data(), ck);
        const RadixFork fa = tree.fork_prefix(head.data(), 6, base);
        check(fa.pin != RadixKvTree::kNoPin && fa.shared.tokens == 48 && fa.shared.resumable_tokens == 32,
              "the fork pins the shared head up to its resume point");
        check(tree.inventory().pinned_blocks == 6, "every shared block carries the pin");

        const std::vector<TokenBlockHash> a = joined(11, 6, 401, 2);
        const std::vector<TokenBlockHash> b = joined(11, 6, 402, 2);
        const std::vector<RadixPages> ap = pages_of(8, next_page), bp = pages_of(8, next_page);
        check(tree.insert(a.data(), 8, base, ap.data()).added == 2, "user A writes only its own two blocks");
        check(tree.insert(b.data(), 8, base, bp.data()).added == 2, "user B writes only its own two blocks");
        check(tree.longest_prefix(a.data(), 8, base).tokens == 64 && tree.longest_prefix(b.data(), 8, base).tokens == 64,
              "both forks read the shared head plus their own suffix");
        check(tree.inventory().blocks == 10, "the shared head is stored once");

        const RadixReclaim evicted = tree.evict_all();
        check(evicted.blocks == 4, "eviction reclaims both unpinned suffixes");
        bool head_pages_kept = true;
        for (const int32_t head_page : hp[0].kv)
            for (const int32_t gone : evicted.kv_pages) head_pages_kept = head_pages_kept && head_page != gone;
        check(head_pages_kept && evicted.kv_pages.size() == 4, "only the suffixes' pages are handed back, never a shared one");
        check(tree.inventory().blocks == 6 && tree.inventory().pinned_blocks == 6,
              "the live fork's shared pages are never reclaimed");
        check(tree.unpin(fa.pin) && !tree.unpin(fa.pin), "unpin takes the handle once");
        check(tree.evict_all().blocks == 6 && tree.inventory().blocks == 0, "after the fork ends the head is reclaimable");
    }

    // ---- LRU order, refcounts and the pages handed back to the KV pool
    {
        KvPool pool;
        pool.set_budget(1ull << 20);
        check(pool.take(1ull << 20), "the pool starts full");

        RadixKvTree tree({8, 32});
        int32_t page = 100;
        const std::vector<TokenBlockHash> a = chain(21, 2), b = chain(22, 2), c = chain(23, 2);
        for (const std::vector<TokenBlockHash>* p : {&a, &b, &c}) {
            const std::vector<RadixPages> pages = pages_of(2, page);
            tree.insert(p->data(), 2, base, pages.data());
        }
        check(tree.inventory().blocks == 6, "three chains are cached");
        const RadixPin pb = tree.pin(b.data(), 2, base);
        check(pb != RadixKvTree::kNoPin && tree.inventory().pinned_blocks == 2, "chain B is pinned");

        const RadixReclaim first = tree.evict(1);
        check(first.blocks == 1 && first.kv_pages.size() == 1 && first.kv_pages[0] == 101,
              "eviction takes the oldest chain's tail first");
        const RadixReclaim rest = tree.evict_all();
        check(rest.blocks == 3, "everything unpinned goes");
        check(tree.inventory().blocks == 2 && tree.inventory().pinned_blocks == 2, "chain B survives on its pin");
        const uint64_t returned = first.kv_bytes + rest.kv_bytes;
        check(returned == 4 * 4096, "the reclaim counts one block's bytes apiece");
        RadixReclaim all = first;
        const RadixReclaim more = rest;
        all.kv_pages.insert(all.kv_pages.end(), more.kv_pages.begin(), more.kv_pages.end());
        all.kv_bytes += more.kv_bytes;
        all.give_back(pool);
        check(pool.free() == returned, "the KV bytes go back to the pool");
        check(tree.unpin(pb) && tree.evict_all().blocks == 2 && tree.inventory().blocks == 0,
              "the last chain goes once its pin is dropped");
    }

    // ---- geometry is snapped to whole blocks and hashes separate blocks
    {
        const RadixGeometry g = RadixGeometry{24, 100}.normalized();
        check(g.valid() && g.recurrent_period == 120, "a period off the block grid snaps up to whole blocks");
        check(radix_block_hash(nullptr, 0, 1) != radix_block_hash(nullptr, 0, 2), "the seed separates a hash space");
        const int32_t x[8] = {1, 2, 3, 4, 5, 6, 7, 8}, y[8] = {1, 2, 3, 4, 5, 6, 7, 9};
        check(radix_block_hash(x, 8) != radix_block_hash(y, 8), "one token changes a block's hash");
        const RadixKey k1{radix_block_hash(x, 8), base}, k1_again{radix_block_hash(x, 8), base};
        const RadixKey k2{radix_block_hash(x, 8), steer_key(2, 750)};
        check(radix_key_hash(k1) == radix_key_hash(k1_again) && radix_key_hash(k1) != radix_key_hash(k2),
              "the key hash covers the modifier, not only the block");
    }

    // ---- the server's slot lifecycle over the tree (src/program/serve/session_engine.cpp, request_restore.cpp)
    //
    // A chain is filed when a read commits a checkpoint, a new prompt looks its block-aligned prefix up and pins it for
    // as long as it runs, and pressure gives up the unpinned leaves.  The modifier a chain was computed with is part of
    // its key, so an abliterated conversation never hands its pages to a base one.
    {
        const RadixGeometry geom = RadixGeometry{8, 32}.normalized();   // 8-token blocks, 32-token checkpoint period
        check(geom.valid() && geom.recurrent_period == 32, "the server's geometry is whole blocks");
        RadixKvTree tree(geom);
        int32_t next_page = 0;
        const CacheModifierKey mod = steer_key(2, 750);   // the same identity modifier_cache_hash keys the cache under
        const std::vector<TokenBlockHash> prompt = chain(11, 6);   // 6 blocks = 48 tokens
        std::vector<RadixPages> pages(6);
        for (RadixPages& p : pages) p = page_set(next_page, 4096);
        // blocks 2 and 4 end at 24 and 40 tokens: only 4 ends on the geometry's 32-token boundary, so only it resumes
        const bool marker[6] = {false, false, true, false, true, false};
        const RadixInsert first = tree.insert(prompt.data(), 6, mod, pages.data(), marker);
        check(first.added == 6 && first.reused == 0, "a read files its whole blocks");

        // the longest prefix, and the deepest recurrent checkpoint inside it, which is where a session may continue
        const RadixFork fork = tree.fork_prefix(prompt.data(), 6, mod);
        check(fork.shared.tokens == 48 && fork.shared.blocks == 6, "the prompt's whole chain is a hit");
        // the deepest checkpoint the chain holds is 40 tokens in (the last 8-token block that ends at one); a session
        // floors it to the geometry's 32-token period before it resumes (Runtime::radix_prefix)
        check(fork.shared.resumable_tokens == 40 && fork.shared.resumable_blocks == 5,
              "the resumable point is the deepest checkpoint of the matched chain");
        check(fork.pin != RadixKvTree::kNoPin, "a lookup that hits pins the chain");
        // a modifier the chain was not read with never shares it
        const RadixFork base = tree.fork_prefix(prompt.data(), 6, CacheModifierKey{});
        check(!base.shared.hit() && base.pin == RadixKvTree::kNoPin, "another modifier's prompt hits nothing");
        // the same tokens under the base key are a chain of their own
        check(tree.insert(prompt.data(), 6, CacheModifierKey{}, pages.data(), nullptr).added == 6,
              "the base chain is filed beside the steered one");
        check(tree.longest_prefix(prompt.data(), 6, CacheModifierKey{}).tokens == 48,
              "and the base prompt now hits its own chain");

        // pressure: the pinned chain keeps its blocks, the unpinned one gives its cells back
        const RadixReclaim gave = tree.evict(1ull << 30);
        check(gave.blocks == 6 && gave.kv_bytes == 6 * 4096,
              "eviction gives up the unpinned chain's blocks and their bytes");
        check(tree.longest_prefix(prompt.data(), 6, mod).tokens == 48, "a pinned chain survives the pressure");
        check(tree.unpin(fork.pin) && !tree.unpin(fork.pin), "a pin is dropped once");
        check(tree.evict(1ull << 30).blocks == 6 && tree.inventory().blocks == 0,
              "the last unpinned chain goes once its pin is dropped");
        check(tree.longest_prefix(prompt.data(), 6, mod).tokens == 0, "and its tokens are read again");

        // the key the tree files a block under carries the modifier identity the cache key hashes
        const SlotModifier steered{-1, 2, 0.75f, kSteerProjectOut};
        check(make_cache_modifier_key(steered) == mod, "the tree's key is the cache's modifier key");
        check(radix_key_hash(RadixKey{prompt[0], mod}) != radix_key_hash(RadixKey{prompt[0], CacheModifierKey{}}),
              "the tree's key hash separates the same block under two modifiers");
    }

    if (fails == 0) std::printf("radix_kv_test: ok\n");
    return fails == 0 ? 0 : 1;
}
