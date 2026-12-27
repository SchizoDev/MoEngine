// include/moengine/program/ram_budget.hpp - unified system-RAM budget planning (--ram-utilization).
// Pure arithmetic - no device, no model, and no OS I/O - so one host unit test checks every clamping,
// override, container-limit, and multi-model hotswap rule used by the C++ CLI and native server.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace moengine::program {

constexpr double kRamUtilizationMin = 0.10;
constexpr double kRamUtilizationMax = 0.95;

/// Hard OS safety floor (MiB) kept free even at high --ram-utilization on small hosts/containers.
constexpr uint64_t kRamReserveFloorMiB = 2048ull;
/// Extra headroom (MiB) kept above ram_reserve_mib by the native multi-model hotswap guard.
constexpr uint64_t kRamFloorBeatMiB = 1024ull;

/// Auto-sized pinned checkpoint pool bounds (MiB) when --ram-utilization is active and --checkpoint-pool-mib
/// is omitted.  Checkpoints are eagerly page-locked at startup, so keep the checkpoint pool bounded while the
/// demand-allocated Unified Elastic Host KV Pool (active off-resident KV + Radix prefix cache + parked
/// conversations + preemption swap buffers) gets 100% of remaining usable RAM (Issue #241).
constexpr uint64_t kAutoCheckpointPoolMinMiB = 256ull;
constexpr uint64_t kAutoCheckpointPoolMaxMiB = 16384ull;
constexpr double kAutoCheckpointPoolShare = 0.05;

/// Proportional split of the unified host conversation cache budget for paged RAM KV.
/// Scales linearly with host RAM (25% metadata with a 512 MiB floor, 75% paged KV pool,
/// 25% of pool for radix boundary checkpoints) without legacy 4 GiB / 2 GiB ceilings (Issue #281).
struct PagedCacheSplit {
    uint64_t meta_bytes = 0;
    uint64_t pool_bytes = 0;
    uint64_t boundary_bytes = 0;
};

inline PagedCacheSplit compute_paged_cache_split(uint64_t total_conv_bytes) {
    PagedCacheSplit s{};
    if (total_conv_bytes == 0) return s;
    const uint64_t meta_floor = 512ull << 20;
    s.meta_bytes = std::min<uint64_t>(total_conv_bytes, std::max<uint64_t>(total_conv_bytes / 4, meta_floor));
    s.pool_bytes = total_conv_bytes > s.meta_bytes ? total_conv_bytes - s.meta_bytes : 0;
    s.boundary_bytes = s.pool_bytes / 4;
    return s;
}

inline bool valid_ram_utilization(double util) {
    return std::isfinite(util) && util >= kRamUtilizationMin && util <= kRamUtilizationMax;
}

struct RamBudgetInput {
    uint64_t total_ram_bytes = 0;        ///< effective total RAM: min(MemTotal, cgroup_limit)
    double ram_utilization = 0.0;        ///< 0 = unset, else [0.10, 0.95]
    int64_t ram_reserve_mib = (int64_t) kRamReserveFloorMiB;
    bool ram_reserve_given = false;
    int64_t conversation_cache_mib = 0;  ///< 0 = off unless auto-enabled by ram_utilization
    bool conversation_cache_mib_given = false;
    int64_t checkpoint_pool_mib = 0;     ///< 0 = auto
    bool checkpoint_pool_mib_given = false;
    int64_t multi_model_count = 1;       ///< >= 2 when server orchestrates multi-model RAM hotswap
    int64_t active_model_ram_mib = 0;    ///< resident RAM held by loaded model weights/experts/runtime
    int64_t parked_models_mib = 0;       ///< resident RAM held by parked sleeping models (weights + checkpoints)
    bool claim_reserved_ram = false;     ///< Pillar 6 opt-in: claim unused usable RAM as shrinkable KV page pool
    uint64_t rlimit_memlock_bytes = 0;   ///< RLIMIT_MEMLOCK cap (0 = unknown/touch-only, UINT64_MAX = unlimited)
};

struct RamBudgetPlan {
    bool applied = false;                ///< true when ram_utilization was valid and total_ram_bytes > 0
    uint64_t total_ram_mib = 0;
    uint64_t usable_ram_mib = 0;
    int64_t ram_reserve_mib = (int64_t) kRamReserveFloorMiB;
    int64_t unified_host_kv_mib = 0;     ///< 100% of remaining usable RAM (usable - active_model - parked_models)
    int64_t conversation_cache_mib = 0;
    int64_t checkpoint_pool_mib = 0;
    int64_t model_cache_mib = 0;         ///< auto multi-model hotswap budget when multi_model_count >= 2
    int64_t ram_floor_mib = 0;           ///< unified OS safety floor (ram_reserve_mib, clamped <= total_ram_mib)
    int64_t reserved_kv_pool_mib = 0;    ///< unused usable RAM claimed by RamKvPagePool (0 unless claim_reserved_ram)
    bool use_mlock = false;              ///< true only when RLIMIT_MEMLOCK covers reserved_kv_pool_mib
    bool mlock_fallback_touch_only = false; ///< true when claiming was requested but RLIMIT_MEMLOCK was too low
};

inline RamBudgetPlan resolve_ram_budget(const RamBudgetInput& in) {
    RamBudgetPlan out{};
    out.ram_reserve_mib = std::max<int64_t>(0, in.ram_reserve_mib);
    out.conversation_cache_mib = std::max<int64_t>(0, in.conversation_cache_mib);
    out.checkpoint_pool_mib = std::max<int64_t>(0, in.checkpoint_pool_mib);

    const uint64_t total_mib = in.total_ram_bytes >> 20;
    out.total_ram_mib = total_mib;

    if (!valid_ram_utilization(in.ram_utilization) || total_mib == 0) {
        return out;
    }

    out.applied = true;

    // Raw usable budget from fraction, floored to whole MiB.
    const long double raw_usable_ld = std::floor((long double) total_mib * (long double) in.ram_utilization);
    const uint64_t raw_usable = raw_usable_ld > 0.0L
        ? (uint64_t) std::min<long double>(raw_usable_ld, (long double) total_mib)
        : 0ull;

    // Reserve keeps at least kRamReserveFloorMiB (unless the entire host/container is smaller than that floor).
    const uint64_t floor_mib = std::min<uint64_t>(kRamReserveFloorMiB, total_mib);
    const uint64_t raw_reserve = total_mib > raw_usable ? total_mib - raw_usable : 0ull;
    const uint64_t reserve_mib = std::max<uint64_t>(floor_mib, raw_reserve);
    const uint64_t usable_mib = total_mib > reserve_mib ? total_mib - reserve_mib : 0ull;

    out.usable_ram_mib = usable_mib;
    out.ram_reserve_mib = (int64_t) std::min<uint64_t>(reserve_mib, (uint64_t) INT64_MAX);

    // Multi-model hotswap floor and budget (native ModelRouter budget logic).
    // reserve_mib already carries the full (1 - ram_utilization) OS reserve (>= kRamReserveFloorMiB),
    // so do not double-subtract kRamFloorBeatMiB on top of it.
    const uint64_t hotswap_floor = std::min<uint64_t>(total_mib, reserve_mib);
    out.ram_floor_mib = (int64_t) std::min<uint64_t>(hotswap_floor, (uint64_t) INT64_MAX);
    if (in.multi_model_count >= 2 && total_mib > hotswap_floor) {
        out.model_cache_mib = (int64_t) std::min<uint64_t>(total_mib - hotswap_floor, (uint64_t) INT64_MAX);
    }

    // Unified Elastic Host KV Pool ledger: 100% of remaining usable RAM after active host weights and parked models.
    // Backed by demand-allocated 4 MiB slabs (zero upfront RAM lock at boot), so solo runs unlock up to the full
    // --ram-utilization envelope while multi-model parking dynamically adjusts the ceiling via CACHE BUDGET.
    const uint64_t active_mib = in.active_model_ram_mib > 0 ? (uint64_t) in.active_model_ram_mib : 0ull;
    const uint64_t parked_mib = in.parked_models_mib > 0 ? (uint64_t) in.parked_models_mib : 0ull;
    const uint64_t non_kv_mib = active_mib <= UINT64_MAX - parked_mib ? active_mib + parked_mib : UINT64_MAX;
    const uint64_t unified_kv_mib = usable_mib > non_kv_mib ? usable_mib - non_kv_mib : 0ull;
    out.unified_host_kv_mib = (int64_t) std::min<uint64_t>(unified_kv_mib, (uint64_t) INT64_MAX);

    // Auto-enable and size RAM conversation/host-KV cache to 100% of remaining usable RAM unless the caller
    // explicitly passed --conversation-cache-mib (including an explicit --conversation-cache-mib 0 off switch).
    if (!in.conversation_cache_mib_given) {
        out.conversation_cache_mib = out.unified_host_kv_mib;
    }

    // Auto-size checkpoint pool unless explicitly passed.
    if (!in.checkpoint_pool_mib_given) {
        if (usable_mib > 0) {
            const uint64_t raw_pool = (uint64_t) std::floor((long double) usable_mib * (long double) kAutoCheckpointPoolShare);
            const uint64_t cap = std::min<uint64_t>(kAutoCheckpointPoolMaxMiB, usable_mib / 8);
            const uint64_t lo = std::min<uint64_t>(kAutoCheckpointPoolMinMiB, cap);
            const uint64_t sized = std::clamp<uint64_t>(raw_pool, lo, cap);
            out.checkpoint_pool_mib = (int64_t) std::min<uint64_t>(sized, (uint64_t) INT64_MAX);
        } else {
            out.checkpoint_pool_mib = 0;
        }
    }

    // Optional hard reservation: claim remaining usable headroom (never touching ram_reserve_mib)
    // as a fault-touched, shrinkable RamKvPagePool so other processes cannot steal the budgeted RAM.
    if (in.claim_reserved_ram && usable_mib > 0) {
        const uint64_t pool_mib = unified_kv_mib;
        out.reserved_kv_pool_mib = (int64_t) std::min<uint64_t>(pool_mib, (uint64_t) INT64_MAX);
        if (pool_mib > 0) {
            constexpr uint64_t kMaxSafeBytes = UINT64_MAX >> 20;
            const uint64_t claim_bytes = pool_mib <= kMaxSafeBytes ? (pool_mib << 20) : UINT64_MAX;
            if (in.rlimit_memlock_bytes >= claim_bytes) {
                out.use_mlock = true;
            } else {
                out.mlock_fallback_touch_only = true;
            }
        }
    }

    return out;
}

}  // namespace moengine::program
