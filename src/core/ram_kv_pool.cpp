// src/core/ram_kv_pool.cpp - block-aligned slab allocator for paged host-RAM KV caches.
#include "moengine/core/ram_kv_pool.hpp"

#include "moengine/log.hpp"
#include "moengine/platform/memory.hpp"

#include <algorithm>
#include <limits>
#include <new>

namespace moengine::core {
namespace {

constexpr size_t kPageLineAlign = 64;

bool checked_align_up(size_t n, size_t a, size_t& out) {
    if (a <= 1) {
        out = n;
        return true;
    }
    if (n > std::numeric_limits<size_t>::max() - (a - 1)) return false;
    out = ((n + (a - 1)) / a) * a;
    return true;
}

}  // namespace

RamKvPagePool::RamKvPagePool(RamKvPoolConfig cfg)
    : slab_pages_(std::max<size_t>(1, cfg.slab_pages)),
      host_pin_(cfg.host_pin),
      budget_bytes_(cfg.budget_bytes),
      pinned_cap_bytes_(std::min(cfg.pinned_cap_bytes, cfg.budget_bytes)) {
    const uint64_t sys_page = moengine::platform::system_page_size();
    slab_align_ = std::max<size_t>(4096, sys_page > 0 ? static_cast<size_t>(sys_page) : 4096);
    if (cfg.page_bytes > 0) {
        size_t aligned_page = 0;
        size_t aligned_slab = 0;
        if (checked_align_up(cfg.page_bytes, kPageLineAlign, aligned_page) &&
            aligned_page <= std::numeric_limits<size_t>::max() / slab_pages_ &&
            checked_align_up(aligned_page * slab_pages_, slab_align_, aligned_slab)) {
            page_bytes_ = aligned_page;
            slab_bytes_ = aligned_slab;
        }
    }
}

RamKvPagePool::~RamKvPagePool() {
    std::lock_guard<std::mutex> lk(mu_);
    for (Slab& s : slabs_) {
        if (s.base != nullptr) release_slab_locked(s);
    }
    slabs_.clear();
    allocated_bytes_ = 0;
    pinned_bytes_ = 0;
    pages_in_use_ = 0;
}

uint64_t RamKvPagePool::budget_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return budget_bytes_;
}

void RamKvPagePool::set_budget_bytes(uint64_t max_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    budget_bytes_ = max_bytes;
    if (pinned_cap_bytes_ > budget_bytes_) pinned_cap_bytes_ = budget_bytes_;
}

bool RamKvPagePool::allocate_slab_locked() {
    if (page_bytes_ == 0 || slab_bytes_ == 0) return false;
    const uint64_t sb = static_cast<uint64_t>(slab_bytes_);
    if (sb > budget_bytes_ || allocated_bytes_ > budget_bytes_ - sb) return false;

    void* raw = ::operator new(slab_bytes_, std::align_val_t(slab_align_), std::nothrow);
    if (raw == nullptr) return false;

    bool pinned = false;
    if (host_pin_.pin != nullptr && host_pin_.unpin != nullptr &&
        sb <= pinned_cap_bytes_ && pinned_bytes_ <= pinned_cap_bytes_ - sb) {
        pinned = host_pin_.pin(raw, slab_bytes_);
        if (!pinned && !pin_warned_) {
            pin_warned_ = true;
            moengine::log::warn("moengine ram_kv_pool",
                                "HostPin::pin failed for %zu MiB slab; falling back to pageable RAM slabs",
                                slab_bytes_ >> 20);
        }
    }

    Slab s;
    s.base = static_cast<uint8_t*>(raw);
    s.bytes = slab_bytes_;
    s.in_use = 0;
    s.pinned = pinned;
    s.used.assign(slab_pages_, 0);

    allocated_bytes_ += static_cast<uint64_t>(slab_bytes_);
    if (pinned) pinned_bytes_ += static_cast<uint64_t>(slab_bytes_);

    // Reuse the lowest vacant slab slot if one was previously released by shrink_empty_slabs().
    for (Slab& slot : slabs_) {
        if (slot.base == nullptr) {
            slot = std::move(s);
            return true;
        }
    }
    slabs_.push_back(std::move(s));
    return true;
}

void RamKvPagePool::release_slab_locked(Slab& s) {
    if (s.base == nullptr) return;
    if (s.pinned && host_pin_.unpin != nullptr) {
        host_pin_.unpin(s.base);
        if (pinned_bytes_ >= static_cast<uint64_t>(s.bytes)) pinned_bytes_ -= static_cast<uint64_t>(s.bytes);
        else pinned_bytes_ = 0;
    }
    ::operator delete(s.base, std::align_val_t(slab_align_));
    if (allocated_bytes_ >= static_cast<uint64_t>(s.bytes)) allocated_bytes_ -= static_cast<uint64_t>(s.bytes);
    else allocated_bytes_ = 0;
    s.base = nullptr;
    s.bytes = 0;
    s.in_use = 0;
    s.pinned = false;
    s.used.clear();
}

bool RamKvPagePool::alloc_pages(size_t count, std::vector<RamKvPage>& out) {
    out.clear();
    if (count == 0) return true;
    if (page_bytes_ == 0 || slab_bytes_ == 0) return false;

    std::lock_guard<std::mutex> lk(mu_);
    out.reserve(count);

    auto take_from_tier = [&](bool want_pinned) {
        for (size_t si = 0; si < slabs_.size() && out.size() < count; ++si) {
            Slab& s = slabs_[si];
            if (s.base == nullptr || s.pinned != want_pinned || s.in_use >= slab_pages_) continue;
            for (size_t pi = 0; pi < slab_pages_ && out.size() < count; ++pi) {
                if (s.used[pi]) continue;
                s.used[pi] = 1;
                ++s.in_use;
                ++pages_in_use_;
                RamKvPage p;
                p.id = static_cast<int32_t>(si * slab_pages_ + pi);
                p.ptr = s.base + pi * page_bytes_;
                p.bytes = page_bytes_;
                p.pinned = s.pinned;
                out.push_back(p);
            }
        }
    };

    // Pass 1: pack into existing slabs (pinned first, lowest slab index first).
    take_from_tier(true);
    if (out.size() < count) take_from_tier(false);

    // Pass 2: lazily allocate new slabs within budget_bytes until count is met.
    std::vector<size_t> created_slabs;
    while (out.size() < count) {
        size_t vacant_idx = slabs_.size();
        for (size_t i = 0; i < slabs_.size(); ++i) {
            if (slabs_[i].base == nullptr) { vacant_idx = i; break; }
        }
        if (!allocate_slab_locked()) {
            // Atomic rollback: return everything we tentatively reserved AND release any slabs created in this call (#300).
            for (const RamKvPage& p : out) {
                const size_t si = static_cast<size_t>(p.id) / slab_pages_;
                const size_t pi = static_cast<size_t>(p.id) % slab_pages_;
                if (si < slabs_.size() && slabs_[si].base != nullptr && pi < slabs_[si].used.size() &&
                    slabs_[si].used[pi]) {
                    slabs_[si].used[pi] = 0;
                    --slabs_[si].in_use;
                    --pages_in_use_;
                }
            }
            for (size_t si : created_slabs) {
                if (si < slabs_.size() && slabs_[si].base != nullptr && slabs_[si].in_use == 0) {
                    release_slab_locked(slabs_[si]);
                }
            }
            while (!slabs_.empty() && slabs_.back().base == nullptr) slabs_.pop_back();
            out.clear();
            return false;
        }
        created_slabs.push_back(vacant_idx);
        take_from_tier(true);
        if (out.size() < count) take_from_tier(false);
    }

    return true;
}

uint8_t* RamKvPagePool::page_ptr(int32_t id) const {
    if (id < 0 || page_bytes_ == 0) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    const size_t si = static_cast<size_t>(id) / slab_pages_;
    const size_t pi = static_cast<size_t>(id) % slab_pages_;
    if (si >= slabs_.size()) return nullptr;
    const Slab& s = slabs_[si];
    if (s.base == nullptr || pi >= s.used.size() || !s.used[pi]) return nullptr;
    return s.base + pi * page_bytes_;
}

void RamKvPagePool::free_pages(const std::vector<int32_t>& ids) {
    if (ids.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (int32_t id : ids) {
        if (id < 0) continue;
        const size_t si = static_cast<size_t>(id) / slab_pages_;
        const size_t pi = static_cast<size_t>(id) % slab_pages_;
        if (si >= slabs_.size()) continue;
        Slab& s = slabs_[si];
        if (s.base == nullptr || pi >= s.used.size() || !s.used[pi]) continue;
        s.used[pi] = 0;
        if (s.in_use > 0) --s.in_use;
        if (pages_in_use_ > 0) --pages_in_use_;
    }
}

uint64_t RamKvPagePool::shrink_empty_slabs() {
    uint64_t freed = 0;
    std::lock_guard<std::mutex> lk(mu_);
    for (Slab& s : slabs_) {
        if (s.base != nullptr && s.in_use == 0) {
            freed += static_cast<uint64_t>(s.bytes);
            release_slab_locked(s);
        }
    }
    while (!slabs_.empty() && slabs_.back().base == nullptr) slabs_.pop_back();
    return freed;
}

RamKvPoolStats RamKvPagePool::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    RamKvPoolStats st;
    st.page_bytes = page_bytes_;
    st.slab_pages = slab_pages_;
    st.budget_bytes = budget_bytes_;
    st.allocated_bytes = allocated_bytes_;
    st.pinned_bytes = pinned_bytes_;
    st.pages_in_use = pages_in_use_;
    st.in_use_bytes = static_cast<uint64_t>(pages_in_use_) * static_cast<uint64_t>(page_bytes_);
    for (const Slab& s : slabs_) {
        if (s.base == nullptr) continue;
        ++st.slabs;
        if (s.pinned) ++st.pinned_slabs;
        st.pages_total += slab_pages_;
    }
    return st;
}

}  // namespace moengine::core
