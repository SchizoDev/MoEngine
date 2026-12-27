// include/moengine/core/ram_kv_pool.hpp - model-specific block-aligned slab allocator for paged host-RAM KV caches.
//
// Each page holds one `block_tokens` (e.g. 256) slice of shareable KV bytes for the loaded model, packed into
// OS-page-aligned slabs (`slab_pages`, default 8) that are optionally page-locked via `HostPin`.  Pages are allocated
// from pinned slabs first and lowest slab index first so long-lived shared prefixes pack densely while ephemeral
// suffixes land in higher slabs that empty cleanly and return synchronously to the OS via `shrink_empty_slabs()`.
#pragma once

#include "moengine/core/conversation_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace moengine::core {

struct RamKvPoolConfig {
    uint64_t budget_bytes = 0;      ///< hard cap on total slab bytes allocated by this pool
    uint64_t pinned_cap_bytes = 0;  ///< max page-locked bytes (<= budget_bytes and <= pinnable_memory() / 2)
    size_t page_bytes = 0;          ///< exact bytes for one token block of shareable KV
    size_t slab_pages = 8;          ///< pages per OS-page-aligned slab
    HostPin host_pin{nullptr, nullptr};  ///< stored by value; null-checked (pin && unpin) before any call
};

struct RamKvPage {
    int32_t id = -1;
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    bool pinned = false;
};

struct RamKvPoolStats {
    size_t page_bytes = 0;
    size_t slab_pages = 0;
    size_t slabs = 0;
    size_t pinned_slabs = 0;
    size_t pages_total = 0;
    size_t pages_in_use = 0;
    uint64_t budget_bytes = 0;
    uint64_t allocated_bytes = 0;
    uint64_t in_use_bytes = 0;
    uint64_t pinned_bytes = 0;
};

/// Thread-safe, block-aligned slab allocator for paged host-RAM KV storage.
class RamKvPagePool {
public:
    explicit RamKvPagePool(RamKvPoolConfig cfg);
    ~RamKvPagePool();

    RamKvPagePool(const RamKvPagePool&) = delete;
    RamKvPagePool& operator=(const RamKvPagePool&) = delete;

    size_t page_bytes() const { return page_bytes_; }
    size_t slab_pages() const { return slab_pages_; }
    uint64_t budget_bytes() const;

    /// Dynamically updates the pool's budget ceiling (e.g. from `CACHE BUDGET <mib>`).  Does not forcibly evict
    /// in-use pages; call `shrink_empty_slabs()` after freeing evicted pages to release memory back to the OS.
    void set_budget_bytes(uint64_t max_bytes);

    /// Allocates `count` pages atomically (all or none).  Prefers pinned slabs first and lowest slab index first.
    /// Returns false without leaking any pages if `budget_bytes` or host allocation prevents fulfilling `count`.
    bool alloc_pages(size_t count, std::vector<RamKvPage>& out);

    /// Returns the host pointer for an allocated page ID, or nullptr if invalid or freed.
    uint8_t* page_ptr(int32_t id) const;

    /// Returns pages to their owning slabs.  Invalid or already-free IDs are safely ignored.
    void free_pages(const std::vector<int32_t>& ids);

    /// Synchronously unpins (`HostPin::unpin`) and frees every slab whose `in_use_pages == 0`.
    /// Returns the total number of slab bytes released back to the OS.
    uint64_t shrink_empty_slabs();

    RamKvPoolStats stats() const;

private:
    struct Slab {
        uint8_t* base = nullptr;
        size_t bytes = 0;
        size_t in_use = 0;
        bool pinned = false;
        std::vector<uint8_t> used;  // 1 if slot is allocated, 0 if free
    };

    bool allocate_slab_locked();
    void release_slab_locked(Slab& s);

    size_t page_bytes_ = 0;
    size_t slab_pages_ = 8;
    size_t slab_bytes_ = 0;
    size_t slab_align_ = 4096;
    HostPin host_pin_{nullptr, nullptr};

    mutable std::mutex mu_;
    uint64_t budget_bytes_ = 0;
    uint64_t pinned_cap_bytes_ = 0;
    uint64_t allocated_bytes_ = 0;
    uint64_t pinned_bytes_ = 0;
    size_t pages_in_use_ = 0;
    bool pin_warned_ = false;
    std::vector<Slab> slabs_;
};

}  // namespace moengine::core
