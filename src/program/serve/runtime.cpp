// src/program/serve/runtime.cpp - lifecycle of the persistent engine.
#include "state.hpp"

#include "moengine/core/on_device.hpp"
#include "moengine/core/trace_recorder.hpp"
#include "moengine/program/ram_budget.hpp"

#include <limits>

namespace moengine::program::serve {

Runtime::~Runtime() {
    stop_split_pipeline();
    reader_stop_.store(true);
    if (reader_.joinable()) reader_.join();
    // a save still in flight lands before the chains it writes into are freed (members go in reverse order: `bs`
    // before the deferrals); solo_out is nulled, its request is gone; skipped when the GPU never confirmed its work
    if (!moengine::core::gpu_left_running().load()) {
        solo_out = nullptr;
        ckd_finish();
    }
    if (moengine::core::trace::Recorder::get().running()) moengine::core::trace::Recorder::get().stop();
}

void Runtime::start_guard() {
    moengine::platform::stop_memory_watchdog();
    guard_floor = moengine::platform::ram_reserve();
    if (guard_floor > 0) moengine::platform::start_ram_guard(guard_floor);
    disk_floor = guard_floor + (1ull << 30);
    // what a stop's error compares against, to tell the engine's own growth from other programs'
    ready_avail = moengine::platform::available_memory();
    ready_rss = (uint64_t) moengine::platform::process_memory().rss_mib << 20;
    shed_drop = 0;
}

void Runtime::shed_if_low() {
    if (moengine::platform::ram_guard_level() == moengine::platform::RamLevel::Ok) return;
    const uint64_t drop = moengine::platform::ram_guard_drops();
    if (drop == shed_drop) return;
    shed_drop = drop;
    // first the prefix tree's least recently used chains: the parked copies it gives up leave RAM (to the disk tier when it
    // is on), so what goes is state no request is reading rather than the copy a request is one window away from
    if (radix) {
        const uint64_t shed = radix_shed(UINT64_MAX);
        if (shed > 0)
            moengine::log::info("moengine serve", "RAM guard: %llu MiB of cached prefixes left the prefix tree",
                              (unsigned long long) (shed >> 20));
    }
    if (conversations) {
        const size_t parked = conversations->size();
        const size_t freed = conversations->clear();
        size_t to_disk = 0;
        for (auto& sc : conversations->take_spilled())
            if (disk.enabled() && !disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.model_state) &&
                disk.put(std::move(sc), kDiskQueueCap))
                ++to_disk;
        if (freed > 0)
            moengine::log::info("moengine serve", "RAM guard: %zu parked conversations (%zu MiB) leave RAM, %zu of them "
                              "to disk", parked, freed >> 20, to_disk);
    }
    if (const size_t pooled = moengine::core::CheckpointBytes::allocator_type::release_pooled(); pooled > 0)
        moengine::log::info("moengine serve", "RAM guard: freed %zu MiB of checkpoint blocks kept for reuse",
                          pooled >> 20);
    const uint64_t before = moengine::platform::available_memory();
    moengine::platform::release_free_heap();
    const uint64_t after = moengine::platform::available_memory();
    moengine::log::info("moengine serve", "RAM guard: free heap returned to the OS, %lld MiB free now (%+lld MiB)",
                      (long long) (after >> 20), ((long long) after - (long long) before) / (1ll << 20));
}

void Runtime::clear_conversation_cache() {
    // Between requests and windows: nothing in flight holds a parked conversation. The RAM tiers of the conversation
    // cache are emptied - the prefix tree's cached chains (the parked copies they give up leave RAM too) and the
    // parked conversations - and nothing is written to the disk tier on the way: what leaves RAM is gone. What a
    // request holds (its slot's conversation, its checkpoints) is not touched.
    uint64_t prefix_bytes = 0;
    if (radix) {
        const moengine::core::RadixReclaim gone = radix->evict_all();
        if (!gone.empty()) {
            prefix_bytes = gone.kv_bytes;
            if (ram_kv_pool) {
                ram_kv_pool->free_pages(gone.kv_pages);
            } else if (conversations) {
                uint64_t freed = 0;
                while (freed < gone.kv_bytes && conversations->size() > 0)
                    freed += conversations->take(0).bytes();
            }
        }
    }
    size_t parked = 0, ram_bytes = 0;
    if (conversations) {
        parked = conversations->size();
        ram_bytes = conversations->clear();
        (void) conversations->take_spilled();   // what leaves the RAM tier is gone: never queued for the disk
    }
    if (ram_kv_pool) (void) ram_kv_pool->shrink_empty_slabs();
    if (const size_t pooled = moengine::core::CheckpointBytes::allocator_type::release_pooled(); pooled > 0)
        moengine::log::info("moengine serve", "cache clear: freed %zu MiB of checkpoint blocks kept for reuse",
                          pooled >> 20);
    moengine::platform::release_free_heap();
    moengine::log::info("moengine serve", "conversation cache cleared: %zu parked conversations (%zu MiB) and %llu MiB "
                      "of cached prefixes left RAM; nothing was written to disk", parked, ram_bytes >> 20,
                      (unsigned long long) (prefix_bytes >> 20));
    if (ram_kv_pool) {
        const auto pst = ram_kv_pool->stats();
        std::printf("CACHE conversations=%zu ram_mib=%zu prefix_mib=%llu paged_ram_pages=%zu paged_ram_pinned_mib=%llu "
                    "paged_ram_shared_hits=%lld\n",
                    parked, ram_bytes >> 20, (unsigned long long) (prefix_bytes >> 20), pst.pages_in_use,
                    (unsigned long long) (pst.pinned_bytes >> 20), (long long) paged_ram_shared_hits);
    } else {
        std::printf("CACHE conversations=%zu ram_mib=%zu prefix_mib=%llu\n", parked, ram_bytes >> 20,
                    (unsigned long long) (prefix_bytes >> 20));
    }
    std::fflush(stdout);
    report_conversations();
}

void Runtime::trim_conversation_cache(uint64_t target_mib) {
    size_t evicted = 0, ram_bytes = 0, remaining = 0, remaining_bytes = 0;
    uint64_t prefix_bytes = 0;
    if (target_mib > 0) {
        const uint64_t cap = std::numeric_limits<size_t>::max() >> 20;
        const size_t target_bytes = target_mib >= cap ? std::numeric_limits<size_t>::max() : (size_t) (target_mib << 20);
        // Evict least-recently-used radix prefix chains first (zero disk writes), matching clear_conversation_cache().
        if (radix) {
            const moengine::core::RadixReclaim gone = radix->evict(target_bytes);
            if (!gone.empty()) {
                prefix_bytes = gone.kv_bytes;
                if (ram_kv_pool) {
                    ram_kv_pool->free_pages(gone.kv_pages);
                    ram_bytes += (size_t) std::min<uint64_t>(gone.bytes(), std::numeric_limits<size_t>::max() - ram_bytes);
                } else if (conversations) {
                    uint64_t freed = 0;
                    while (freed < gone.kv_bytes && conversations->size() > 0) {
                        freed += conversations->take(0).bytes();
                        ++evicted;
                    }
                    ram_bytes += (size_t) std::min<uint64_t>(freed, std::numeric_limits<size_t>::max() - ram_bytes);
                }
            }
        }
        if (conversations && ram_bytes < target_bytes) {
            const auto [n, freed] = conversations->trim_bytes(target_bytes - ram_bytes, /*no_spill=*/true);
            evicted += n;
            ram_bytes += freed;
        }
    }
    if (ram_kv_pool) (void) ram_kv_pool->shrink_empty_slabs();
    if (conversations) {
        remaining = conversations->size();
        remaining_bytes = conversations->bytes();
    }
    if (const size_t pooled = moengine::core::CheckpointBytes::allocator_type::release_pooled(); pooled > 0)
        moengine::log::info("moengine serve", "cache trim: freed %zu MiB of checkpoint blocks kept for reuse",
                          pooled >> 20);
    moengine::platform::release_free_heap();
    moengine::log::info("moengine serve", "conversation cache trimmed (target %llu MiB): %zu parked conversations "
                      "(%zu MiB) and %llu MiB of cached prefixes left RAM, %zu (%zu MiB) kept; nothing was written to disk",
                      (unsigned long long) target_mib, evicted, ram_bytes >> 20,
                      (unsigned long long) (prefix_bytes >> 20), remaining, remaining_bytes >> 20);
    if (ram_kv_pool) {
        const auto pst = ram_kv_pool->stats();
        std::printf("CACHE conversations=%zu ram_mib=%zu prefix_mib=%llu remaining_conversations=%zu "
                    "remaining_ram_mib=%zu paged_ram_pages=%zu paged_ram_pinned_mib=%llu paged_ram_shared_hits=%lld\n",
                    evicted, ram_bytes >> 20, (unsigned long long) (prefix_bytes >> 20), remaining,
                    (remaining_bytes + pst.allocated_bytes) >> 20, pst.pages_in_use,
                    (unsigned long long) (pst.pinned_bytes >> 20), (long long) paged_ram_shared_hits);
    } else {
        std::printf("CACHE conversations=%zu ram_mib=%zu prefix_mib=%llu remaining_conversations=%zu remaining_ram_mib=%zu\n",
                    evicted, ram_bytes >> 20, (unsigned long long) (prefix_bytes >> 20), remaining, remaining_bytes >> 20);
    }
    std::fflush(stdout);
    report_conversations();
}

uint64_t Runtime::reclaim_cold_ram_kv(uint64_t need_bytes) {
    if (need_bytes == 0) return 0;
    uint64_t freed = 0;
    // 1. Evict oldest unpinned Radix prefix blocks first (zero disk writes).
    if (radix) {
        const moengine::core::RadixReclaim gone = radix->evict(need_bytes);
        if (!gone.empty()) {
            if (ram_kv_pool) {
                ram_kv_pool->free_pages(gone.kv_pages);
                freed += gone.bytes();
            } else if (conversations) {
                uint64_t conv_freed = 0;
                while (conv_freed < gone.kv_bytes && conversations->size() > 0)
                    conv_freed += conversations->take(0).bytes();
                freed += conv_freed;
            }
        }
    }
    // 2. Trim oldest parked conversations from RAM (never spilling to disk).
    if (conversations && freed < need_bytes) {
        const auto [n, conv_freed] = conversations->trim_bytes(need_bytes - freed, /*no_spill=*/true);
        (void) n;
        freed += conv_freed;
    }
    if (ram_kv_pool) (void) ram_kv_pool->shrink_empty_slabs();
    if (freed > 0) moengine::platform::release_free_heap();
    return freed;
}

void Runtime::rebalance_unified_ram_ledger() {
    if (unified_host_kv_budget_bytes_ == 0) return;
    const uint64_t active_host_b = active_host_kv_bytes();
    const uint64_t swap_b = swap_preempt_bytes();
    // Active off-resident KV takes priority over cold stored cache; reserve only swap preemption buffers from its cap.
    const uint64_t host_cap_b = unified_host_kv_budget_bytes_ > swap_b ? (unified_host_kv_budget_bytes_ - swap_b) : 0;
    sync_host_kv_budget(host_cap_b);
    const uint64_t non_cache_b = active_host_b <= UINT64_MAX - swap_b ? active_host_b + swap_b : UINT64_MAX;
    const uint64_t cache_cap_b = unified_host_kv_budget_bytes_ > non_cache_b
        ? (unified_host_kv_budget_bytes_ - non_cache_b)
        : 0;
    if (ram_kv_pool) {
        const moengine::program::PagedCacheSplit split =
            moengine::program::compute_paged_cache_split(cache_cap_b);
        const uint64_t meta_b = split.meta_bytes;
        const uint64_t pool_b = split.pool_bytes;
        if (conversations) conversations->set_budget((size_t) meta_b);
        ram_kv_pool->set_budget_bytes(pool_b);
        if (radix) {
            radix->set_boundary_budget(split.boundary_bytes);
            const auto pst = ram_kv_pool->stats();
            if (pst.allocated_bytes > pool_b) {
                const moengine::core::RadixReclaim gone = radix->evict(pst.allocated_bytes - pool_b);
                ram_kv_pool->free_pages(gone.kv_pages);
            }
        }
        (void) ram_kv_pool->shrink_empty_slabs();
    } else {
        if (conversations) conversations->set_budget((size_t) cache_cap_b);
        if (radix) radix->set_boundary_budget(cache_cap_b / 4);
    }
}

void Runtime::set_conversation_cache_budget(uint64_t target_mib) {
    const uint64_t cap = std::numeric_limits<size_t>::max() >> 20;
    const size_t target_bytes = target_mib >= cap ? std::numeric_limits<size_t>::max() : (size_t) (target_mib << 20);
    unified_host_kv_budget_bytes_ = target_bytes;
    size_t remaining = 0, remaining_bytes = 0, budget_bytes = target_bytes;
    rebalance_unified_ram_ledger();
    const uint64_t active_host_b = active_host_kv_bytes();
    const uint64_t swap_b = swap_preempt_bytes();
    const uint64_t host_cap_b = target_bytes > swap_b ? (target_bytes - swap_b) : 0;
    if (ram_kv_pool) {
        const auto pst = ram_kv_pool->stats();
        if (conversations) {
            remaining = conversations->size();
            remaining_bytes = conversations->bytes() + (size_t) pst.allocated_bytes;
        }
    } else if (conversations) {
        remaining = conversations->size();
        remaining_bytes = conversations->bytes();
        if (active_host_b == 0 && swap_b == 0) budget_bytes = conversations->budget();
    }
    moengine::platform::release_free_heap();
    moengine::log::info("moengine serve",
                        "unified host KV budget updated: budget=%zu MiB remaining_conversations=%zu remaining_ram_mib=%zu "
                        "host_kv_used_mib=%llu swap_preempt_mib=%llu",
                        budget_bytes >> 20, remaining, remaining_bytes >> 20,
                        (unsigned long long) (active_host_b >> 20), (unsigned long long) (swap_b >> 20));
    if (ram_kv_pool) {
        const auto pst = ram_kv_pool->stats();
        std::printf("CACHE budget_mib=%zu remaining_conversations=%zu remaining_ram_mib=%zu paged_ram_pages=%zu "
                    "paged_ram_pinned_mib=%llu paged_ram_shared_hits=%lld host_kv_used_mib=%llu host_kv_budget_mib=%llu "
                    "swap_preempt_mib=%llu\n",
                    budget_bytes >> 20, remaining, remaining_bytes >> 20, pst.pages_in_use,
                    (unsigned long long) (pst.pinned_bytes >> 20), (long long) paged_ram_shared_hits,
                    (unsigned long long) (active_host_b >> 20), (unsigned long long) (host_cap_b >> 20),
                    (unsigned long long) (swap_b >> 20));
    } else {
        std::printf("CACHE budget_mib=%zu remaining_conversations=%zu remaining_ram_mib=%zu host_kv_used_mib=%llu "
                    "host_kv_budget_mib=%llu swap_preempt_mib=%llu\n",
                    budget_bytes >> 20, remaining, remaining_bytes >> 20,
                    (unsigned long long) (active_host_b >> 20), (unsigned long long) (host_cap_b >> 20),
                    (unsigned long long) (swap_b >> 20));
    }
    std::fflush(stdout);
    report_conversations();
}

bool Runtime::ckd_inflight(const void* key) const {
    if (key == nullptr) return false;
    if (ckd.pending() == key || ckd_peer.pending() == key) return true;
    for (int i = 0; i < ckd_further_n; ++i) if (ckd_further[i].pending() == key) return true;
    return false;
}

void Runtime::ckd_finish() {
    // every card's key first: a failed part belongs to whichever checkpoint its bytes were saved into
    std::vector<const void*> keys;
    if (const void* dst = ckd.pending()) keys.push_back(dst);
    if (const void* dst = ckd_peer.pending()) keys.push_back(dst);
    for (int i = 0; i < ckd_further_n; ++i) if (const void* dst = ckd_further[i].pending()) keys.push_back(dst);
    std::string ce;
    bool ok = true;
    const bool any = !keys.empty();
    if (ckd.pending() != nullptr) ok = ckd.finish(ce);
    if (ckd_peer.pending()) {
        const moengine::core::OnDevice on(ckd_peer_dev);
        ok = ckd_peer.finish(ce) && ok;
    }
    for (int i = 0; i < ckd_further_n; ++i) if (ckd_further[i].pending()) {
        const moengine::core::OnDevice on(ckd_further_dev[i]);
        ok = ckd_further[i].finish(ce) && ok;
    }
    if (!any || ok) return;
    moengine::log::error("moengine serve", "%s", ce.c_str());
    // the failed checkpoint lives in one of the chains the pool trims: a turn checkpoint sits in its slot's
    std::vector<std::vector<ConvCheckpoint>*> chains{&checks};
    if (solo_out != nullptr) chains.push_back(&solo_out->checks);
    for (BSlot& s : bs) chains.push_back(&s.checks);
    for (std::vector<ConvCheckpoint>* ch : chains)
        ch->erase(std::remove_if(ch->begin(), ch->end(),
                                 [&](const ConvCheckpoint& k) {
                                     return std::find(keys.begin(), keys.end(), k.state_a.data()) != keys.end();
                                 }), ch->end());
}

bool Runtime::touch_check(int64_t to, ConvCheckpoint::Source source) {
    for (ConvCheckpoint& c : checks)
        if ((int64_t) c.ids.size() == to) {   // a turn end or the root outranks a stride that landed on it
            c.used = ++check_clock;
            if (source > c.source) c.source = source;
            return true;
        }
    return false;
}

void Runtime::keep_check(ConvCheckpoint&& c) {
    c.used = ++check_clock;
    checks.push_back(std::move(c));
    while ((int) checks.size() > o.prompt_cache) {
        std::vector<uint64_t> stamps;
        stamps.reserve(checks.size());
        for (const ConvCheckpoint& k : checks) stamps.push_back(k.used);
        const size_t victim = moengine::program::conv_cache::eviction_victim(stamps.data(), stamps.size(), o.prompt_cache);
        if (ckd_inflight(checks[victim].state_a.data())) {
            ckd_finish();   // a failed save drops its own checkpoint: look again
            continue;
        }
        checks.erase(checks.begin() + (std::ptrdiff_t) victim);
    }
    trim_check_pool();
}

bool Runtime::capture_check(moengine::model::ModelSession& s, int64_t to, ConvCheckpoint::Source source, const int32_t* ids,
                            std::vector<ImgKey> imgs, ConvCheckpoint& c) {
    c.source = source;
    c.ids.assign(ids, ids + to);
    c.imgs = std::move(imgs);
    moengine::core::RunningState rs;
    state_refused = false;
    if (const moengine::model::Result r = s.running_state(to, true, rs); !r.ok()) {
        err = r.message;
        state_refused = true;
        return false;
    }
    c.state_a.resize(rs.bytes());
    std::memcpy(c.state_a.data(), rs.head.data(), rs.head.size());
    // each card's part on its own device
    const std::vector<moengine::core::SaveSegment> seg{{c.state_a.data() + rs.head.size(), rs.regions}};
    // every caller drains the pending save first (ckd_finish), so nothing but this checkpoint's own part is in flight here
    if (!ckd.save(seg, (cudaStream_t) rs.stream, c.state_a.data(), err)) return false;
    // a later card's part can fail while an earlier one is still on its way into these bytes, and the caller destroys
    // `c` (it is in no chain yet, so ckd_finish must not run here): let every part keyed to them land first
    const void* key = c.state_a.data();
    const auto settle = [this, key](std::string& fe) {
        if (ckd.pending() == key) ckd.finish(fe);
        if (ckd_peer.pending() == key) {
            const moengine::core::OnDevice on(ckd_peer_dev);
            ckd_peer.finish(fe);
        }
        for (int i = 0; i < kFurtherCkpt; ++i) if (ckd_further[i].pending() == key) {
            const moengine::core::OnDevice on(ckd_further_dev[i]);
            ckd_further[i].finish(fe);
        }
    };
    if (!rs.peer_regions.empty()) {
        const moengine::core::OnDevice on(rs.peer_device);
        ckd_peer_dev = rs.peer_device;
        const std::vector<moengine::core::SaveSegment> ps{{c.state_a.data() + rs.head.size() + rs.regions_bytes(), rs.peer_regions}};
        if (!ckd_peer.save(ps, (cudaStream_t) rs.peer_stream, c.state_a.data(), err)) {
            std::string fe;
            settle(fe);
            return false;
        }
    }
    size_t skip = rs.head.size() + rs.regions_bytes() + moengine::core::RunningState::sum(rs.peer_regions);
    int fi = 0;
    for (const moengine::core::RunningState::LaterCard& later : rs.further) {
        if (later.regions.empty()) continue;
        if (fi >= kFurtherCkpt) {
            ckd_further_n = fi;
            err = "a layer split runs on at most 8 cards";
            std::string fe;
            settle(fe);
            return false;
        }
        const moengine::core::OnDevice on(later.device);
        ckd_further_dev[fi] = later.device;
        const std::vector<moengine::core::SaveSegment> later_seg{{c.state_a.data() + skip, later.regions}};
        if (!ckd_further[fi].save(later_seg, (cudaStream_t) later.stream, c.state_a.data(), err)) {
            std::string fe;
            settle(fe);
            return false;
        }
        skip += moengine::core::RunningState::sum(later.regions);
        ++fi;
    }
    for (int i = fi; i < ckd_further_n; ++i) if (ckd_further[i].pending()) {
        const moengine::core::OnDevice on(ckd_further_dev[i]);
        if (!ckd_further[i].finish(err)) {
            std::string fe;
            settle(fe);
            return false;
        }
    }
    ckd_further_n = fi;
    return true;
}

void Runtime::note_state_refused(const char* what, const std::string& why) {
    static std::vector<std::string> said;
    const std::string key = std::string(what) + ": " + why;
    for (const std::string& k : said)
        if (k == key) return;
    said.push_back(key);
    moengine::log::warn("moengine serve", "%s skipped: %s (the conversation is read again when it returns)", what, why.c_str());
}

bool Runtime::slot_turn_checkpoint(int b) {
    BSlot& sl = bs[(size_t) b];
    if (o.prompt_cache <= 0) return true;
    ckd_finish();   // the save before this one lands first
    ConvCheckpoint c;
    if (!capture_check(slot_session(b), sl.p, ConvCheckpoint::kTurnEnd, sl.ids.data(), sl.imgs, c)) {
        if (!state_refused) return false;
        note_state_refused("a turn checkpoint", err);
        err.clear();
        return true;
    }
    c.used = ++check_clock;
    // the slot's shortest checkpoint stays (a system prompt other requests may share); its longest gives way to this one
    if (sl.checks.size() > 1) {
        size_t longest = 0;
        for (size_t i = 1; i < sl.checks.size(); ++i)
            if (sl.checks[i].ids.size() > sl.checks[longest].ids.size()) longest = i;
        sl.checks.erase(sl.checks.begin() + (std::ptrdiff_t) longest);
    }
    sl.checks.push_back(std::move(c));
    trim_check_pool();
    return true;
}

namespace {
// A checkpoint's running-state bytes, every card's part.
uint64_t state_bytes(const ConvCheckpoint& c) {
    uint64_t n = c.state_a.size() + c.state_b.size() + c.state_c.size() + c.state_d.size() + c.state_e.size();
    for (const ConvCheckpoint& p : c.stage_parts) n += state_bytes(p);
    return n;
}

// Whether any cached block of `ids` is still live in the prefix tree under `mod`: an inactive chain's checkpoints
// get no branch protection (there is no KV left there to resume from).
bool radix_branch_live(const std::optional<moengine::core::RadixKvTree>& radix,
                       const std::vector<int32_t>& ids, const moengine::core::CacheModifierKey& mod) {
    if (!radix || ids.empty()) return false;
    const int32_t block = (int32_t) radix->tokens_per_block();
    const int32_t n = block > 0 ? (int32_t) ((int64_t) ids.size() / block) : 0;
    if (n < 1) return false;
    std::vector<moengine::core::TokenBlockHash> hashes((size_t) n);
    for (int32_t i = 0; i < n; ++i)
        hashes[(size_t) i] = moengine::core::radix_block_hash(ids.data() + (int64_t) i * block, block, kRadixTokenSeed);
    return radix->longest_prefix(hashes.data(), n, mod).hit();
}
}  // namespace

void Runtime::trim_check_pool() {
    for (;;) {   // the pool every chain shares: the solo session's, the one a request in another slot set aside, every slot's
        std::vector<std::vector<ConvCheckpoint>*> chains{&checks};
        std::vector<const moengine::core::ConversationStateKey*> states{&live_state};
        if (solo_out != nullptr) {
            chains.push_back(&solo_out->checks);
            states.push_back(&solo_out->state);
        }
        for (BSlot& s : bs) {
            chains.push_back(&s.checks);
            states.push_back(&s.state);
        }
        std::vector<std::vector<moengine::program::conv_cache::PoolEntry>> entries(chains.size());
        std::vector<const ConvCheckpoint*> deepest(chains.size(), nullptr);
        size_t held = 0;
        uint64_t held_bytes = 0;
        for (size_t i = 0; i < chains.size(); ++i) {
            entries[i].reserve(chains[i]->size());
            for (const ConvCheckpoint& k : *chains[i]) {
                entries[i].push_back({k.used, (int64_t) k.ids.size(), 0});
                held_bytes += state_bytes(k);
                if (deepest[i] == nullptr || k.ids.size() > deepest[i]->ids.size()) deepest[i] = &k;
            }
            held += chains[i]->size();
        }
        const size_t most = moengine::program::conv_cache::pool_most(o.prompt_cache, o.batch);
        if (held <= most && (check_bytes == 0 || held_bytes <= check_pool * check_bytes)) return;
        // Label the chains whose deepest checkpoint still has live KV blocks in the prefix tree by branch, so the
        // pool evicts intermediate checkpoints before any branch's sole deep recurring resume point.
        std::vector<moengine::program::conv_cache::BranchPath> paths(chains.size());
        for (size_t i = 0; i < chains.size(); ++i) {
            if (deepest[i] == nullptr || deepest[i]->ids.empty()) continue;
            paths[i].active = radix_branch_live(radix, deepest[i]->ids, states[i]->mod);
            paths[i].ids = deepest[i]->ids.data();
            paths[i].n = deepest[i]->ids.size();
        }
        const std::vector<uint64_t> branches = moengine::program::conv_cache::assign_branch_ids(paths);
        for (size_t i = 0; i < entries.size(); ++i)
            for (auto& e : entries[i]) e.branch = branches[i];
        const auto [chain, at] = moengine::program::conv_cache::pool_victim_branch_aware(entries);
        if (chain >= chains.size()) return;   // no checkpoint left to give: nothing can be trimmed
        std::vector<ConvCheckpoint>& ch = *chains[chain];
        if (ckd_inflight(ch[at].state_a.data())) {
            ckd_finish();   // a failed save drops its own checkpoint: look again
            continue;
        }
        ch.erase(ch.begin() + (std::ptrdiff_t) at);
    }
}

void Runtime::trace_error_dump() {
    auto& rec = moengine::core::trace::Recorder::get();
    if (!rec.running()) return;   // no recorder, or none left: a dump here would push the useful ones out
    if (!moengine::core::take_last_look()) return;   // this process's one look: an exit reached after this dump (an
                                                   // _Exit calling last_look) must not write a second one
    rec.stop();   // dump_now wants the recorder's thread stopped; its last drain is the rings' last
    std::string path, e;
    if (rec.dump_now("error", path, e)) moengine::log::warn("moengine trace", "error dump %s", path.c_str());
    else moengine::log::warn("moengine trace", "error dump failed: %s", e.c_str());
}

int Runtime::execute() {
    moengine::core::trace::bind_lane(0);   // this thread's events are lane 0's, the recorder's "command" lane
    if (const double s = moengine::core::diagnostics().trace_ring_s; s > 0) {
        std::string rerr;
        const std::string dir = moengine::core::diagnostics().trace_dir.empty() ? "moengine-traces"
                                                                              : moengine::core::diagnostics().trace_dir;
        if (!moengine::core::trace::Recorder::get().start(s, dir, rerr))
            moengine::log::warn("moengine serve", "--trace-ring ignored: %s", rerr.c_str());
    } else if (moengine::core::diagnostics().trace_gap_ms > 0) {
        moengine::log::warn("moengine serve", "--trace-gap-ms without --trace-ring: the gap trigger needs "
                          "--trace-ring and stays off");
    }
    // every abrupt exit (end_engine, a GPU-left-running _Exit, a CUDA fault) gets its one bounded last look at the
    // rings through core::last_look; with no recorder running the dump returns at once
    moengine::core::last_look_fn().store(&last_look_dump);
    if (const int code = init_before_input()) { trace_error_dump(); return code; }
    if (const int code = init_protocol()) { trace_error_dump(); return code; }
    if (const int code = announce()) { trace_error_dump(); return code; }
    if (const int code = init_after_input()) { trace_error_dump(); return code; }
    const int code = run_requests();
    if (code != 0) trace_error_dump();   // the ERR path that ends the engine; a clean exit (0) dumps nothing
    return code;
}

int Runtime::run_requests() {
    for (;;) {
        const Flow flow = dispatch();
        if (flow == Flow::error) {
            if (moengine::core::gpu_left_running().load()) {   // the teardown would wait for the stuck window forever
                moengine::log::error("moengine serve", "the GPU did not finish a released window: ending without the CUDA teardown");
                moengine::core::last_look("error");   // the recorder's last look before the process is gone
                std::fflush(stdout);
                std::_Exit(1);
            }
            return 1;
        }
        if (flow == Flow::quit) return shutdown();
    }
}

// Whether the disk tier needs no new copy of a conversation: it is short (below the disk's minimum, or below
// --conversation-cache-min-tokens when that is higher), or a stored prefix of it reaches within
// kDiskStaleTokens of the chain's deepest checkpoint (the point its next turn goes on from; a restore
// from that copy reads the rest again).  Each turn of a growing conversation is not written again in full.
bool Runtime::bind_slot_modifier(int b, const moengine::core::SlotModifier& mod, int32_t lora_milli) {
    // a start without batch slots serves one request at a time in slot 0, the solo session
    const int slots = bs.empty() ? 1 : (int) bs.size();
    if (b < 0 || b >= slots) {
        err = "a modifier of a slot this engine does not have";
        return false;
    }
    const float scale = (float) lora_milli / 1000.0f;
    BSlot* sl = bs.empty() ? nullptr : &bs[(size_t) b];
    const int32_t old_lora = sl != nullptr ? sl->modifier.lora_id : -1;
    bool acquired = false;
    if (mod.lora_id >= 0 && mod.lora_id != old_lora) {
        std::string lerr;
        if (!loras.acquire(mod.lora_id, lerr)) {
            err = lerr;
            return false;
        }
        acquired = true;
    }
    moengine::model::Result r = slot_session(b).set_slot_modifier(b, mod, mod_table, steering, loras, scale);
    if (!r.ok()) {
        if (acquired) loras.release(mod.lora_id);
        err = r.message;
        return false;
    }
    if (!mod_table.set_slot(b, mod)) {
        if (acquired) loras.release(mod.lora_id);
        err = "the modifier table holds fewer slots than this engine runs";
        return false;
    }
    if (acquired && old_lora >= 0) loras.release(old_lora);
    if (sl != nullptr) {
        sl->modifier = mod;
        sl->lora_scale = scale;
    }
    return true;
}

void Runtime::release_slot_modifier(int b) {
    const int slots = bs.empty() ? 1 : (int) bs.size();
    if (b < 0 || b >= slots) return;
    BSlot* sl = bs.empty() ? nullptr : &bs[(size_t) b];
    const int32_t old_lora = sl != nullptr ? sl->modifier.lora_id : -1;
    if (!mod_table.has_any_active() && (sl == nullptr || sl->modifier.is_base())) return;   // the stock model runs
    if (sl != nullptr) {
        sl->modifier = {};
        sl->lora_scale = 1.0f;
    }
    mod_table.clear_slot(b);
    const moengine::model::Result r = slot_session(b).set_slot_modifier(b, mod_table.slot(b), mod_table, steering, loras, 1.0f);
    if (old_lora >= 0) loras.release(old_lora);
    if (!r.ok())
        moengine::log::warn("moengine serve", "slot %d's modifier was not cleared: %s", b, r.message.c_str());
}

std::vector<moengine::core::TokenBlockHash> Runtime::hash_blocks(const std::vector<int32_t>& ids,
                                                                 const std::vector<ImgKey>& imgs) const {
    if (!radix || ids.empty()) return {};
    const int32_t block = (int32_t) radix->tokens_per_block();
    std::vector<moengine::core::RadixImageSpan> spans;
    spans.reserve(imgs.size());
    for (const ImgKey& im : imgs) spans.push_back({im.start, im.hash});
    return moengine::core::radix_hash_blocks(ids.data(), (int64_t) ids.size(), spans.empty() ? nullptr : spans.data(),
                                             spans.size(), block, kv_layout_hash, kRadixTokenSeed);
}

void Runtime::radix_record(const std::vector<int32_t>& ids, const std::vector<ConvCheckpoint>& checks,
                           const moengine::core::ConversationStateKey& state) {
    if (!radix || ram_kv_pool) return;   // when RamKvPagePool is active, RadixKvTree only stores page-backed blocks
    const int32_t block = (int32_t) radix->tokens_per_block();
    const int32_t n = block > 0 ? (int32_t) ((int64_t) ids.size() / block) : 0;
    if (n < 1) return;
    std::vector<moengine::core::TokenBlockHash> hashes((size_t) n);
    for (int32_t i = 0; i < n; ++i)
        hashes[(size_t) i] = moengine::core::radix_block_hash(ids.data() + (int64_t) i * block, block, kRadixTokenSeed);
    // the markers: a checkpoint at length `to` covers every full block up to `to / block`, so mark its last full
    // block even when `to` is not an exact multiple of `block` (real prompt and turn lengths almost never align to
    // 256/1024/8192). Also mark block `n - 1` when no checkpoint sits past it so a live conversation's own blocks are
    // discoverable in the prefix tree.
    std::unique_ptr<bool[]> marker(new bool[(size_t) n]());
    for (const ConvCheckpoint& c : checks) {
        const int64_t to = (int64_t) c.ids.size();
        const int32_t blk = to >= block ? std::min<int32_t>(n, (int32_t) (to / block)) : 0;
        if (blk > 0) marker[(size_t) (blk - 1)] = true;
    }
    std::vector<moengine::core::RadixPages> pages((size_t) n);
    const uint64_t cells = slot_session(0).cells_bytes(block);
    for (int32_t i = 0; i < n; ++i) pages[(size_t) i].kv_bytes = cells;
    const moengine::core::RadixInsert in =
        radix->insert(hashes.data(), n, state.mod, pages.data(), marker.get());
    (void) in;
}

moengine::core::RadixMatch Runtime::radix_prefix(const std::vector<int32_t>& ids,
                                               const moengine::core::ConversationStateKey& state,
                                               moengine::core::RadixPin& pin) {
    pin = moengine::core::RadixKvTree::kNoPin;
    moengine::core::RadixMatch none;
    if (!radix) return none;
    const int32_t block = (int32_t) radix->tokens_per_block();
    const int32_t n = block > 0 ? (int32_t) ((int64_t) ids.size() / block) : 0;
    ++radix_lookups;
    if (n < 1) return none;
    std::vector<moengine::core::TokenBlockHash> hashes((size_t) n);
    for (int32_t i = 0; i < n; ++i)
        hashes[(size_t) i] = moengine::core::radix_block_hash(ids.data() + (int64_t) i * block, block, kRadixTokenSeed);
    const moengine::core::CacheModifierKey key = state.mod;
    const moengine::core::RadixFork fork = radix->fork_prefix(hashes.data(), n, key);
    moengine::core::RadixMatch m = fork.shared;
    // a session resumes only where a recurrent state is stored, on the geometry's own boundaries
    const int64_t period = radix_geometry.recurrent_period;
    if (period > 0 && m.resumable_tokens > 0) m.resumable_tokens = m.resumable_tokens / period * period;
    if (m.resumable_tokens <= 0) {
        if (fork.pin != moengine::core::RadixKvTree::kNoPin) radix->unpin(fork.pin);
        return none;
    }
    pin = fork.pin;
    ++radix_hits;
    return m;
}

void Runtime::radix_unpin(moengine::core::RadixPin pin) {
    if (radix && pin != moengine::core::RadixKvTree::kNoPin && !radix->unpin(pin))
        moengine::log::warn("moengine serve", "a radix pin was dropped twice");
}

uint64_t Runtime::radix_shed(uint64_t need_bytes) {
    if (!radix || !conversations) return 0;
    const moengine::core::RadixReclaim r = radix->evict(need_bytes);
    if (r.empty()) return 0;
    if (ram_kv_pool) {
        ram_kv_pool->free_pages(r.kv_pages);
        (void) ram_kv_pool->shrink_empty_slabs();
        return r.bytes();
    }
    // the parked copies of the chains the tree gave up leave the RAM tier, the ones the disk tier holds first
    uint64_t freed = 0;
    while (freed < r.kv_bytes && conversations->size() > 0) {
        moengine::core::SavedConversation s = conversations->take(0);
        const uint64_t bytes = s.bytes();
        if (disk.enabled() && bytes > 0 && !disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.model_state) &&
            !disk.put(std::move(s), kDiskQueueCap)) {
            moengine::log::warn("moengine serve",
                                "radix_shed: disk spillover failed for %llu-byte conversation; RAM entry still reclaimed",
                                (unsigned long long) bytes);
        }
        freed += bytes;
    }
    for (auto& s : conversations->take_spilled()) {
        if (disk.enabled() && !disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.model_state) &&
            !disk.put(std::move(s), kDiskQueueCap)) {
            moengine::log::warn("moengine serve", "radix_shed: disk spillover failed for spilled conversation");
        }
    }
    return freed;
}

std::string Runtime::radix_line() const {
    if (!radix) return std::string();
    const moengine::core::RadixInventory inv = radix->inventory();
    char line[192];
    std::snprintf(line, sizeof line, "blocks=%d pinned=%d tokens=%lld mib=%llu lookups=%lld hits=%lld",
                  inv.blocks, inv.pinned_blocks, (long long) inv.tokens,
                  (unsigned long long) (inv.bytes() >> 20), (long long) radix_lookups, (long long) radix_hits);
    return line;
}

bool Runtime::disk_has(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, const moengine::core::ConversationStateKey& state) {
    if ((int64_t) ids.size() < std::max<int64_t>(disk_min_tokens(), o.conversation_cache_min_tokens)) return true;
    int64_t deepest = 0;
    for (const ConvCheckpoint& c : cks) deepest = std::max<int64_t>(deepest, (int64_t) c.ids.size());
    if (deepest <= 0) deepest = (int64_t) ids.size();
    const auto m = disk.best(ids.data(), ids.size(), imgs, state);
    return m.tokens > 0 && m.tokens + kDiskStaleTokens >= deepest;
}

int Runtime::shutdown() {
    if (moengine::core::gpu_left_running().load()) {   // the teardown would wait for unconfirmed GPU work forever
        moengine::log::error("moengine serve", "the GPU did not confirm earlier work: ending without the CUDA teardown");
        moengine::core::last_look("error");   // the recorder's last look before the process is gone
        std::fflush(stdout);
        std::_Exit(1);
    }
    (void) drain_split_pipeline();
    stop_split_pipeline();
    // the conversations this process holds go to the disk tier before it ends
    if (disk.enabled()) {
        const auto t0 = Clock::now();
        const size_t written = spill_to_disk(true, SIZE_MAX);
        const auto st = disk.stats();
        moengine::log::info("moengine serve", "conversation cache: %zu conversations written to disk at exit in %.0f ms; "
                          "on disk %zu (%.2f GiB); since the start written %zu (%.2f GiB, %.2f GiB with the shared "
                          "files they reuse), read back %zu (%.2f GiB), evicted %zu, dropped %zu", written,
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), st.files,
                          (double) st.bytes / 1073741824.0, st.written, (double) st.written_bytes / 1073741824.0,
                          (double) st.whole_bytes / 1073741824.0, st.restored, (double) st.read_bytes / 1073741824.0,
                          st.evicted, st.dropped);
    }
    if (const std::string tree = radix_line(); !tree.empty())
        moengine::log::info("moengine serve", "prefix tree: %s", tree.c_str());
    at_exit();
    return 0;
}

}  // namespace moengine::program::serve
