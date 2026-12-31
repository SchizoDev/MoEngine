// src/core/kv_rollback.hpp - transactional multi-array KV grow-or-rollback helper.
// Authored by Gemini (Antigravity).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace moengine::core {

template <typename Growable>
struct KvGrowItem {
    Growable* array = nullptr;
    uint64_t target_bytes = 0;
};

template <typename Growable>
inline KvGrowItem<Growable> make_kv_grow_item(Growable& arr, uint64_t target_bytes) {
    return KvGrowItem<Growable>{&arr, target_bytes};
}

template <typename Growable>
inline KvGrowItem<Growable> make_kv_grow_item(std::unique_ptr<Growable>& ptr, uint64_t target_bytes) {
    return KvGrowItem<Growable>{ptr.get(), target_bytes};
}

template <typename Growable>
inline KvGrowItem<Growable> make_kv_grow_item(const std::unique_ptr<Growable>& ptr, uint64_t target_bytes) {
    return KvGrowItem<Growable>{ptr.get(), target_bytes};
}

/// Transactionally grows every non-null item in `items` via `ensure_fn(*arr, target_bytes, err)`.
/// If any item fails mid-loop:
///   1. Calls `before_trim()` (e.g. drain stream / invalidate CUDA graphs before unmapping extents).
///   2. Trims all previously grown non-null items in reverse order back to their pre-call `backed()` bytes.
///   3. Surfaces `!arr.usable()` in `err` if any touched array became unusable.
///   4. Calls `after_trim(any_unusable)` exactly once (e.g. reclaim/regrow expert caches).
/// Returns true iff every non-null item succeeded.
template <typename Growable, typename EnsureFn, typename BeforeTrimFn, typename AfterTrimFn>
bool ensure_all_or_rollback(const std::vector<KvGrowItem<Growable>>& items,
                            EnsureFn&& ensure_fn,
                            BeforeTrimFn&& before_trim,
                            AfterTrimFn&& after_trim,
                            std::string& err) {
    struct GrownRecord {
        Growable* array = nullptr;
        uint64_t prev_backed_bytes = 0;
    };
    std::vector<GrownRecord> grown;
    grown.reserve(items.size());

    for (const auto& item : items) {
        if (!item.array) continue;
        const uint64_t prev_backed_bytes = item.array->backed();
        if (!ensure_fn(*item.array, item.target_bytes, err)) {
            bool any_unusable = !item.array->usable();
            before_trim();
            for (size_t i = grown.size(); i > 0; --i) {
                const auto& rec = grown[i - 1];
                rec.array->trim(rec.prev_backed_bytes);
                if (!rec.array->usable()) any_unusable = true;
            }
            if (any_unusable) {
                if (!err.empty()) err += "; ";
                err += "VMM array became unusable during KV grow/rollback";
            }
            after_trim(any_unusable);
            return false;
        }
        grown.push_back(GrownRecord{item.array, prev_backed_bytes});
    }
    return true;
}

}  // namespace moengine::core
