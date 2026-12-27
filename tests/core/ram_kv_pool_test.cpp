// tests/core/ram_kv_pool_test.cpp - CPU unit tests for RamKvPagePool & RadixKvTree paged KV integration.
#include "moengine/core/radix_kv.hpp"
#include "moengine/core/ram_kv_pool.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <set>
#include <vector>

using namespace moengine::core;

namespace {

int g_fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fails;
    }
}

struct MockPinState {
    int pin_calls = 0;
    int unpin_calls = 0;
    bool fail_pin = false;
    std::set<void*> active;
};

MockPinState* g_mock = nullptr;

bool mock_pin(void* p, size_t) {
    ++g_mock->pin_calls;
    if (g_mock->fail_pin) return false;
    g_mock->active.insert(p);
    return true;
}

void mock_unpin(void* p) {
    ++g_mock->unpin_calls;
    g_mock->active.erase(p);
}

void test_slab_growth_pinning_and_shrink() {
    MockPinState st;
    g_mock = &st;

    RamKvPoolConfig cfg;
    cfg.page_bytes = 4096;
    cfg.slab_pages = 4;               // 16 KiB per slab
    cfg.budget_bytes = 3 * 16384;     // max 3 slabs = 12 pages
    cfg.pinned_cap_bytes = 2 * 16384; // max 2 pinned slabs = 8 pages
    cfg.host_pin = HostPin{mock_pin, mock_unpin};

    RamKvPagePool pool(cfg);
    check(pool.stats().slabs == 0 && pool.stats().allocated_bytes == 0, "lazy slab allocation starts at 0");

    std::vector<RamKvPage> p1;
    check(pool.alloc_pages(4, p1) && p1.size() == 4, "allocate 4 pages fills slab 0");
    check(p1[0].pinned && pool.stats().slabs == 1 && pool.stats().pinned_slabs == 1, "slab 0 is pinned");
    for (const auto& p : p1) {
        check(pool.page_ptr(p.id) == p.ptr && p.ptr != nullptr, "page_ptr matches allocated ptr");
        std::memset(p.ptr, 0xA5, p.bytes);
    }

    std::vector<RamKvPage> p2;
    check(pool.alloc_pages(6, p2) && p2.size() == 6, "allocate 6 more pages spans slab 1 (pinned) and slab 2 (pageable)");
    check(pool.stats().slabs == 3 && pool.stats().pinned_slabs == 2, "pinned_cap_bytes enforced at 2 pinned slabs");
    check(p2[0].pinned && p2[3].pinned && !p2[4].pinned && !p2[5].pinned, "pinned slabs allocated before pageable slab");

    // Budget cap: only 2 pages remain; asking for 3 must fail atomically without leaking pages.
    std::vector<RamKvPage> over;
    check(!pool.alloc_pages(3, over) && over.empty(), "over-budget alloc fails atomically");
    check(pool.stats().pages_in_use == 10, "failed alloc leaks 0 pages");

    // Free the 2 pages in slab 2 -> shrink_empty_slabs frees slab 2 synchronously.
    pool.free_pages({p2[4].id, p2[5].id});
    check(pool.page_ptr(p2[4].id) == nullptr, "freed page_ptr returns nullptr");
    const uint64_t freed = pool.shrink_empty_slabs();
    check(freed == 16384 && pool.stats().slabs == 2, "shrink_empty_slabs releases empty pageable slab 2");

    // Free slab 0 -> shrink unpins and releases slab 0.
    pool.free_pages({p1[0].id, p1[1].id, p1[2].id, p1[3].id});
    const uint64_t freed0 = pool.shrink_empty_slabs();
    check(freed0 == 16384 && pool.stats().slabs == 1 && st.unpin_calls == 1 && st.active.size() == 1,
          "shrink_empty_slabs unpins empty pinned slab 0");

    // Dynamic budget update via set_budget_bytes.
    pool.set_budget_bytes(16384);
    check(pool.budget_bytes() == 16384, "set_budget_bytes updates ceiling");
    check(!pool.alloc_pages(1, over), "alloc beyond tightened budget refused");

    // Free remaining pages in slab 1 and verify destructor / shrink leaves 0 active pins.
    pool.free_pages({p2[0].id, p2[1].id, p2[2].id, p2[3].id});
    pool.shrink_empty_slabs();
    check(pool.stats().slabs == 0 && st.active.empty(), "all slabs and pins cleanly released");
}

void test_null_host_pin_and_pin_failure_fallback() {
    // Null callbacks must never crash.
    RamKvPoolConfig null_cfg;
    null_cfg.page_bytes = 4096;
    null_cfg.slab_pages = 2;
    null_cfg.budget_bytes = 16384;
    null_cfg.pinned_cap_bytes = 16384;
    null_cfg.host_pin = HostPin{nullptr, nullptr};
    RamKvPagePool null_pool(null_cfg);
    std::vector<RamKvPage> p;
    check(null_pool.alloc_pages(2, p) && p.size() == 2 && !p[0].pinned, "null HostPin falls back to pageable");

    // Failing HostPin::pin falls back gracefully without failing allocation.
    MockPinState st;
    st.fail_pin = true;
    g_mock = &st;
    RamKvPoolConfig fail_cfg = null_cfg;
    fail_cfg.host_pin = HostPin{mock_pin, mock_unpin};
    RamKvPagePool fail_pool(fail_cfg);
    check(fail_pool.alloc_pages(2, p) && p.size() == 2 && !p[0].pinned && fail_pool.stats().pinned_slabs == 0,
          "HostPin::pin failure falls back gracefully to pageable slabs");
}

void test_radix_collect_boundary_budget_and_hash_isolation() {
    // 1. Key isolation: layout_hash and ImgKey mix cleanly into block hashes.
    std::vector<int32_t> toks(512);
    for (int i = 0; i < 512; ++i) toks[(size_t) i] = i + 1;
    const auto h_base = radix_hash_blocks(toks.data(), 512, nullptr, 0, 256, 0x1111ull);
    const auto h_layout = radix_hash_blocks(toks.data(), 512, nullptr, 0, 256, 0x2222ull);
    check(h_base.size() == 2 && h_layout.size() == 2 && h_base[0] != h_layout[0] && h_base[1] != h_layout[1],
          "different layout_hash isolates block hashes");

    const RadixImageSpan img_b0{100, 0xDEADull};
    const auto h_img0 = radix_hash_blocks(toks.data(), 512, &img_b0, 1, 256, 0x1111ull);
    check(h_img0[0] != h_base[0] && h_img0[1] == h_base[1],
          "image overlapping block 0 changes block 0 hash only");

    // 2. BoundaryState budget cap & collect_pages.
    RadixKvTree tree({256, 256});
    tree.set_boundary_budget(1024);  // allows at most 2 boundaries of 512B each
    const CacheModifierKey mod{};

    std::vector<TokenBlockHash> chain = {10, 20, 30, 40};
    std::vector<RadixPages> pages(4);
    for (int i = 0; i < 4; ++i) {
        pages[(size_t) i].kv = {100 + i};
        pages[(size_t) i].kv_bytes = 4096;
        auto payload = std::make_shared<int>(i + 1);
        pages[(size_t) i].boundary = RadixBoundary{payload, 512, (int64_t) (i + 1) * 256};
    }
    const bool ck[4] = {true, true, true, true};
    const RadixInsert ins = tree.insert(chain.data(), 4, mod, pages.data(), ck);
    check(ins.added == 4, "inserted 4 blocks with boundaries");
    const RadixInventory inv = tree.inventory();
    check(inv.boundary_bytes <= 1024 && inv.kv_bytes == 4 * 4096,
          "boundary_budget_bytes strips oldest unpinned interior boundaries while keeping all KV pages");

    std::vector<int32_t> collected;
    RadixBoundary deepest{};
    int32_t deepest_block = -1;
    check(tree.collect_pages(chain.data(), 4, mod, collected, &deepest, &deepest_block), "collect_pages succeeds");
    check(collected == std::vector<int32_t>({100, 101, 102, 103}), "collect_pages returns exact page IDs");
    check(deepest.data != nullptr && deepest_block == 3 && deepest.positions == 1024,
          "collect_pages returns deepest surviving BoundaryState");

    // 3. collect_pages rejects page-less ghost blocks.
    RadixKvTree ghost({256, 256});
    std::vector<RadixPages> empty_pages(2);
    empty_pages[0].kv_bytes = 4096;
    empty_pages[1].kv_bytes = 4096;
    ghost.insert(chain.data(), 2, mod, empty_pages.data(), nullptr);
    check(!ghost.collect_pages(chain.data(), 2, mod, collected), "collect_pages rejects page-less ghost blocks");
}

void test_randomized_zero_leak_cycles() {
    RamKvPoolConfig cfg;
    cfg.page_bytes = 4096;
    cfg.slab_pages = 4;
    cfg.budget_bytes = 8 * 16384;  // 32 pages max
    cfg.pinned_cap_bytes = 0;

    RamKvPagePool pool(cfg);
    RadixKvTree tree({8, 8});
    const CacheModifierKey mod{};

    std::mt19937_64 rng(42);
    std::vector<RadixPin> live_pins;

    for (int iter = 0; iter < 5000; ++iter) {
        const int op = (int) (rng() % 10);
        if (op < 5) {
            // Insert a chain of 1..6 blocks sharing a small root alphabet.
            const int len = 1 + (int) (rng() % 6);
            std::vector<TokenBlockHash> h((size_t) len);
            h[0] = 1 + (rng() % 3);
            for (int i = 1; i < len; ++i) h[(size_t) i] = 10 + (rng() % 12);

            // Pin-before-evict protocol!
            RadixFork fk = tree.fork_prefix(h.data(), len, mod);
            const int reused = fk.shared.blocks;
            const int need = len - reused;
            if (need > 0) {
                std::vector<RamKvPage> got;
                if (!pool.alloc_pages((size_t) need, got)) {
                    RadixReclaim gone = tree.evict((uint64_t) need * pool.page_bytes());
                    pool.free_pages(gone.kv_pages);
                    pool.alloc_pages((size_t) need, got);
                }
                if ((int) got.size() == need) {
                    std::vector<RadixPages> rp((size_t) len);
                    for (int i = reused; i < len; ++i) {
                        rp[(size_t) i].kv = {got[(size_t) (i - reused)].id};
                        rp[(size_t) i].kv_bytes = pool.page_bytes();
                    }
                    RadixInsert in = tree.insert(h.data(), len, mod, rp.data());
                    // Return any un-adopted pages cleanly.
                    std::vector<int32_t> unused;
                    const int adopt_lo = std::max(0, in.reused - reused);
                    const int adopt_hi = adopt_lo + in.added;
                    for (int k = 0; k < need; ++k) {
                        if (k < adopt_lo || k >= adopt_hi) unused.push_back(got[(size_t) k].id);
                    }
                    pool.free_pages(unused);
                }
            }
            if (fk.pin != RadixKvTree::kNoPin) {
                if ((rng() % 4) == 0 && live_pins.size() < 4) live_pins.push_back(fk.pin);
                else tree.unpin(fk.pin);
            }
        } else if (op < 7 && !live_pins.empty()) {
            tree.unpin(live_pins.back());
            live_pins.pop_back();
        } else if (op < 9) {
            RadixReclaim gone = tree.evict(4 * pool.page_bytes());
            pool.free_pages(gone.kv_pages);
            pool.shrink_empty_slabs();
        } else {
            RadixReclaim gone = tree.evict_all();
            pool.free_pages(gone.kv_pages);
            pool.shrink_empty_slabs();
        }
    }

    for (RadixPin p : live_pins) tree.unpin(p);
    live_pins.clear();
    RadixReclaim rest = tree.evict_all();
    pool.free_pages(rest.kv_pages);
    pool.shrink_empty_slabs();

    check(tree.inventory().blocks == 0 && pool.stats().pages_in_use == 0 && pool.stats().slabs == 0,
          "5000 randomized insert/fork/unpin/evict cycles leak 0 pages and 0 slabs");
}

void test_rollback_and_overflow() {
    // #300: Failed multi-slab allocation must immediately release newly allocated slabs.
    RamKvPoolConfig cfg;
    cfg.page_bytes = 4096;
    cfg.slab_pages = 1;
    cfg.budget_bytes = 8192;
    RamKvPagePool pool(cfg);
    std::vector<RamKvPage> pages;
    check(!pool.alloc_pages(3, pages), "#300 failed alloc returns false");
    check(pages.empty(), "#300 failed alloc leaves out empty");
    const RamKvPoolStats st = pool.stats();
    check(st.allocated_bytes == 0 && st.slabs == 0 && st.pages_in_use == 0,
          "#300 failed alloc immediately releases newly allocated slabs");

    // #333: Overflowing page_bytes / slab_pages must fail safely without wrapping.
    RamKvPoolConfig ov;
    ov.page_bytes = SIZE_MAX - 8;
    ov.slab_pages = 2;
    ov.budget_bytes = UINT64_MAX;
    RamKvPagePool ov_pool(ov);
    check(!ov_pool.alloc_pages(1, pages) && ov_pool.stats().allocated_bytes == 0,
          "#333 overflowing slab sizing rejected safely");
}

}  // namespace

int main() {
    test_slab_growth_pinning_and_shrink();
    test_null_host_pin_and_pin_failure_fallback();
    test_radix_collect_boundary_budget_and_hash_isolation();
    test_randomized_zero_leak_cycles();
    test_rollback_and_overflow();
    std::printf("%s\n", g_fails ? "FAILED" : "all passed");
    return g_fails ? 1 : 0;
}
