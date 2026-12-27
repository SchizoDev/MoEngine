// include/moengine/program/vram_budget.hpp - the two VRAM knobs of a small card: the routed experts' floor
// (--expert-cache-min-gib) and the KV's ceiling (--kv-vram-max-gib).  Pure arithmetic - no device, no model - so one unit
// test checks the clamping every plan follows.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace moengine::program {

constexpr uint64_t kGiB = 1073741824ull;
/// A card up to this size is the 16 GiB class the start's recommendation names (a 16 GiB card reports a little under
/// 16 GiB of usable memory).
constexpr uint64_t kNarrowVramBytes = 17ull * kGiB;
constexpr int64_t kNarrowVramContext = 131072;   ///< the context from which one slot's cells outgrow the expert cache
constexpr int kNarrowVramSlots = 8;              ///< the slots above which the cells pass the expert cache

/// GiB as bytes; 0 for a flag left out (0 or less is off).  Saturate instead of wrapping an out-of-range value.
inline uint64_t gib_bytes(double gib) {
    if (std::isnan(gib) || !(gib > 0.0)) return 0;
    if (std::isinf(gib)) return std::numeric_limits<uint64_t>::max();
    const long double bytes = (long double) gib * (long double) kGiB;
    if (bytes >= (long double) std::numeric_limits<uint64_t>::max()) return std::numeric_limits<uint64_t>::max();
    return (uint64_t) bytes;
}

inline uint64_t saturating_add_bytes(uint64_t a, uint64_t b) {
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    return a > max - b ? max : a + b;
}

inline uint64_t saturating_mul_bytes(uint64_t a, uint64_t b) {
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    return a != 0 && b > max / a ? max : a * b;
}

/// The slots of an expert cache whose slots are `slot_bytes` that hold `min_bytes` from its front, rounded up and never
/// past `full_slots` (0: no floor).
inline int64_t floor_slots(uint64_t min_bytes, uint64_t slot_bytes, int64_t full_slots) {
    if (min_bytes == 0 || slot_bytes == 0 || full_slots <= 0) return 0;
    const uint64_t k = min_bytes / slot_bytes + (min_bytes % slot_bytes != 0 ? 1 : 0);
    return (int64_t) std::min<uint64_t>(k, (uint64_t) full_slots);
}

/// The floor a cache must keep, in slots: the prompt chunk's own, raised to the operator's.
inline int64_t floor_with_chunk(int64_t chunk_slots, int64_t min_slots) { return std::max(chunk_slots, min_slots); }

/// A KV pool's budget: the room the model leaves it, capped to the ceiling (`max_gib`; 0 = no ceiling).
inline uint64_t kv_pool_budget(uint64_t room, double max_gib) {
    const uint64_t cap = gib_bytes(max_gib);
    return cap > 0 && cap < room ? cap : room;
}

/// The device bytes an elastic KV may still take: `spare` is what the card leaves it, `backed` what the sessions hold
/// now.  With a ceiling the KV stops at it whatever the card has (0 = no ceiling: `spare`).
inline int64_t kv_spare_capped(int64_t spare, uint64_t max_bytes, uint64_t backed) {
    if (max_bytes == 0) return spare;
    const uint64_t left = max_bytes > backed ? max_bytes - backed : 0;
    return std::min(spare, (int64_t) std::min<uint64_t>(left, (uint64_t) INT64_MAX));
}

/// Presence-aware form for the canonical byte cap: zero is a real cap, not an omitted flag.
inline int64_t kv_spare_capped(int64_t spare, uint64_t max_bytes, uint64_t backed, bool max_bytes_given) {
    if (!max_bytes_given) return spare;
    const uint64_t left = max_bytes > backed ? max_bytes - backed : 0;
    return std::min(spare, (int64_t) std::min<uint64_t>(left, (uint64_t) INT64_MAX));
}

/// A start that serves a very long context in many slots on a 16 GiB card: every conversation's cells come out of the
/// expert cache, so the two knobs above decide whether the routed experts stay resident.
inline bool narrow_vram_oversubscribed(uint64_t card_bytes, int64_t max_context, int slots) {
    return card_bytes > 0 && card_bytes <= kNarrowVramBytes && max_context >= kNarrowVramContext && slots > kNarrowVramSlots;
}

/// The canonical budget flags shared by the CLI, LoadRequest and model backends.  `kv_max_mib` is the derived legacy
/// view; canonical callers set `kv_max_bytes` and `kv_max_bytes_given`, including an explicit zero.
struct KvBudgetOptions {
    double gpu_memory_utilization = 0.0;   ///< 0 = unset, else [0.10, 0.98]
    int64_t kv_max_tokens = 0;             ///< 0 = auto unless kv_max_tokens_given
    bool kv_max_tokens_given = false;
    uint64_t kv_max_bytes = 0;             ///< canonical hard byte cap
    bool kv_max_bytes_given = false;
    int64_t kv_max_mib = 0;                ///< derived/legacy view, used only without a canonical byte cap
    double expert_cache_min_gib = 0.0;     ///< routed-expert VRAM floor (GiB, 0 = auto)
};

inline bool kv_byte_cap_given(const KvBudgetOptions& o) {
    return o.gpu_memory_utilization > 0.0 || o.kv_max_bytes_given || o.kv_max_mib > 0;
}

inline bool kv_token_cap_given(const KvBudgetOptions& o) {
    return o.kv_max_tokens_given || o.kv_max_tokens > 0;
}

inline bool kv_budget_constrained(const KvBudgetOptions& o) {
    return kv_byte_cap_given(o) || kv_token_cap_given(o);
}

/// Non-KV VRAM used measured AFTER initial KV allocations (`current_kv_bytes`) are already resident in
/// `total_b - free_b`.  Subtracts `current_kv_bytes` before adding `reserve_bytes` so utilization ceilings
/// represent total KV capacity rather than double-counting already-allocated KV.
inline uint64_t post_session_non_kv_used_bytes(uint64_t total_b, uint64_t free_b,
                                               uint64_t current_kv_bytes, uint64_t reserve_bytes) {
    const uint64_t used_b = total_b > free_b ? total_b - free_b : 0;
    const uint64_t non_kv_b = used_b > current_kv_bytes ? used_b - current_kv_bytes : 0;
    return saturating_add_bytes(non_kv_b, reserve_bytes);
}

/// Total KV room available above `reserve_bytes`, measured AFTER `current_kv_bytes` is already allocated.
inline uint64_t post_session_kv_room_bytes(uint64_t free_b, uint64_t current_kv_bytes, uint64_t reserve_bytes) {
    const uint64_t free_plus_kv = saturating_add_bytes(free_b, current_kv_bytes);
    return free_plus_kv > reserve_bytes ? free_plus_kv - reserve_bytes : 0;
}

/// Inputs for the unified vLLM-style KV pool budget resolver (#69).  `fixed_bytes` is KV overhead that does not scale
/// with positions (for example a sliding-window ring); it is excluded from the per-token token count.  DSA, indexer and
/// MTP rows that do scale with positions belong in `bytes_per_token`, not in this fixed field.
struct KvBudgetInput : KvBudgetOptions {
    uint64_t total_vram_bytes = 0;         ///< Total GPU VRAM in bytes
    uint64_t non_kv_used_bytes = 0;        ///< VRAM consumed by weights + runtime scratch
    uint64_t expert_cache_min_bytes = 0;   ///< Reserved VRAM floor for routed experts (--expert-cache-min-gib)
    uint64_t bytes_per_token = 0;          ///< Total KV bytes per pooled token across all attention layers
    uint64_t fixed_bytes = 0;              ///< Fixed KV overhead, separate from per-token bytes
    uint64_t free_room_bytes = 0;          ///< Fallback available VRAM room when gpu_memory_utilization == 0
    bool free_room_given = false;          ///< explicit zero room differs from an unspecified room
};

inline KvBudgetInput kv_budget_input(const KvBudgetOptions& options) {
    KvBudgetInput in;
    static_cast<KvBudgetOptions&>(in) = options;
    in.expert_cache_min_bytes = gib_bytes(options.expert_cache_min_gib);
    return in;
}

struct KvBudgetPlan {
    uint64_t resolved_bytes = 0;           ///< bytes available to the KV pool now
    uint64_t resolved_mib = 0;
    int64_t resolved_tokens = 0;           ///< pooled positions after subtracting fixed_bytes
    /// Tightest explicit utilization/byte/token limit, before the current free-room fallback.  UINT64_MAX means no
    /// explicit limit; this lets a later elastic grow use a cap that was above the room at startup.
    uint64_t limit_bytes = std::numeric_limits<uint64_t>::max();
    uint64_t byte_limit_bytes = std::numeric_limits<uint64_t>::max();  ///< utilization/byte cap only
    uint64_t token_limit_bytes = std::numeric_limits<uint64_t>::max(); ///< converted token cap only
    const char* binding_constraint = "auto";
    bool valid = true;
    const char* error = nullptr;
};

/// Resolve the unified KV pool budget across the composable modes:
///   1. --gpu-memory-utilization (0.10..0.98)
///   2. --kv-max-tokens
///   3. the canonical byte cap (--kv-max-mib and its aliases)
/// `resolved_bytes` is the current pool budget; `limit_bytes` is the explicit future growth limit.  Zero available room
/// stays zero rather than being replaced by a larger cap.  Arithmetic saturates, and an unrepresentable token count or
/// a positive token cap with zero bytes/token is invalid rather than silently ignored.
inline KvBudgetPlan resolve_kv_pool_budget(const KvBudgetInput& in) {
    KvBudgetPlan out{};
    const bool utilization = in.gpu_memory_utilization > 0.0 && in.total_vram_bytes > 0 &&
                             std::isfinite(in.gpu_memory_utilization);
    const bool room_known = in.free_room_given || in.free_room_bytes > 0 || utilization;
    uint64_t budget = room_known ? in.free_room_bytes : std::numeric_limits<uint64_t>::max();
    bool have_limit = false;
    auto apply_limit = [&](uint64_t cap, const char* name) {
        have_limit = true;
        out.limit_bytes = std::min(out.limit_bytes, cap);
        // A positive cap cannot make a zero-room budget nonzero.  A zero cap is binding even when room is already zero.
        if (cap < budget || (cap == 0 && budget == 0)) {
            budget = cap;
            out.binding_constraint = name;
        }
    };

    if (utilization) {
        const long double target_value = (long double) in.total_vram_bytes * (long double) in.gpu_memory_utilization;
        const uint64_t target = target_value >= (long double) std::numeric_limits<uint64_t>::max()
                                    ? std::numeric_limits<uint64_t>::max() : (uint64_t) target_value;
        // Subtract in two steps: non_kv_used + expert_cache_min must not overflow.
        uint64_t util_budget = target > in.non_kv_used_bytes ? target - in.non_kv_used_bytes : 0;
        util_budget = util_budget > in.expert_cache_min_bytes ? util_budget - in.expert_cache_min_bytes : 0;
        budget = util_budget;
        have_limit = true;
        out.limit_bytes = util_budget;
        out.byte_limit_bytes = util_budget;
        out.binding_constraint = "gpu-memory-utilization";
    }
    if (in.kv_max_bytes_given) {
        out.byte_limit_bytes = std::min(out.byte_limit_bytes, in.kv_max_bytes);
        apply_limit(in.kv_max_bytes, "kv-max-mib");
    } else if (in.kv_max_mib > 0) {
        const uint64_t max = std::numeric_limits<uint64_t>::max();
        const uint64_t cap = (uint64_t) in.kv_max_mib > (max >> 20) ? max : (uint64_t) in.kv_max_mib << 20;
        out.byte_limit_bytes = std::min(out.byte_limit_bytes, cap);
        apply_limit(cap, "kv-max-mib");
    }

    const bool tokens_given = in.kv_max_tokens_given || in.kv_max_tokens > 0;
    if (tokens_given) {
        if (in.kv_max_tokens < 0) {
            out.valid = false;
            out.error = "kv-max-tokens must be nonnegative";
            out.binding_constraint = "kv-max-tokens";
        } else if (in.kv_max_tokens > 0 && in.bytes_per_token == 0) {
            out.valid = false;
            out.error = "kv-max-tokens needs a positive bytes-per-token geometry";
            out.binding_constraint = "kv-max-tokens";
        } else {
            // A token cap covers fixed KV overhead plus the requested positions.  Saturating addition/multiplication
            // makes an overflowing request non-binding instead of wrapping it into a small, unsafe cap.
            uint64_t cap = in.fixed_bytes;
            if (in.kv_max_tokens > 0)
                cap = saturating_add_bytes(cap, saturating_mul_bytes((uint64_t) in.kv_max_tokens, in.bytes_per_token));
            out.token_limit_bytes = cap;
            apply_limit(cap, "kv-max-tokens");
        }
    }

    // With neither a measured room nor a constraint, preserve the old empty default.  Once a cap is present, an
    // unspecified room is unbounded for the purpose of finding the tightest explicit limit.
    if (!room_known && !have_limit) budget = 0;
    out.resolved_bytes = budget;
    out.resolved_mib = budget >> 20;
    if (in.bytes_per_token > 0) {
        const uint64_t variable = budget > in.fixed_bytes ? budget - in.fixed_bytes : 0;
        const uint64_t tokens = variable / in.bytes_per_token;
        if (tokens > (uint64_t) INT64_MAX) {
            out.resolved_tokens = INT64_MAX;
            out.valid = false;
            out.error = "resolved KV token count exceeds int64";
        } else {
            out.resolved_tokens = (int64_t) tokens;
        }
    }
    return out;
}

struct KvBudgetFit {
    bool ok = true;
    bool too_many_bytes = false;
    bool too_many_tokens = false;
};

/// Verify whether a startup KV requirement fits within the resolved budget plan.
inline KvBudgetFit check_kv_budget_fit(const KvBudgetOptions& o, const KvBudgetPlan& plan,
                                       uint64_t required_bytes, int64_t required_tokens) {
    KvBudgetFit fit{};
    if (!plan.valid) {
        fit.ok = false;
        return fit;
    }
    fit.too_many_bytes = kv_byte_cap_given(o) && required_bytes > plan.byte_limit_bytes;
    fit.too_many_tokens = kv_token_cap_given(o) && required_tokens > o.kv_max_tokens;
    fit.ok = !fit.too_many_bytes && !fit.too_many_tokens;
    return fit;
}

}  // namespace moengine::program
