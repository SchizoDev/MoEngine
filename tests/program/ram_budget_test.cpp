#include "moengine/program/ram_budget.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace moengine::program;

namespace {

int g_failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

void test_validation() {
    check(!valid_ram_utilization(0.0), "0.0 is not active utilization");
    check(!valid_ram_utilization(-0.5), "negative rejected");
    check(!valid_ram_utilization(0.099), "below 0.10 rejected");
    check(valid_ram_utilization(0.10), "0.10 accepted");
    check(valid_ram_utilization(0.80), "0.80 accepted");
    check(valid_ram_utilization(0.95), "0.95 accepted");
    check(!valid_ram_utilization(0.951), "above 0.95 rejected");
    check(!valid_ram_utilization(1.0), "1.0 rejected");
    check(!valid_ram_utilization(std::numeric_limits<double>::quiet_NaN()), "NaN rejected");
    check(!valid_ram_utilization(std::numeric_limits<double>::infinity()), "Inf rejected");
}

void test_64g_single_model() {
    RamBudgetInput in{};
    in.total_ram_bytes = 64ull << 30;  // 65536 MiB
    in.ram_utilization = 0.80;
    const RamBudgetPlan p = resolve_ram_budget(in);
    check(p.applied, "64G plan applied");
    check(p.total_ram_mib == 65536, "64G total_ram_mib");
    check(p.usable_ram_mib == 52428, "64G usable_ram_mib");
    check(p.ram_reserve_mib == 13108, "64G ram_reserve_mib");
    check(p.unified_host_kv_mib == 52428, "64G unified_host_kv_mib (100% of remaining usable RAM)");
    check(p.conversation_cache_mib == 52428, "64G auto conversation_cache_mib uses full unified ledger");
    check(p.checkpoint_pool_mib == 2621, "64G auto checkpoint_pool_mib (5% of usable)");
    check(p.model_cache_mib == 0, "single model has model_cache_mib == 0");
    check(p.ram_floor_mib == 13108, "ram_floor_mib = reserve (no +1024 double subtraction)");
}

void test_64g_multi_model() {
    RamBudgetInput in{};
    in.total_ram_bytes = 64ull << 30;
    in.ram_utilization = 0.80;
    in.multi_model_count = 2;
    in.active_model_ram_mib = 2500;
    in.parked_models_mib = 30000;
    const RamBudgetPlan p = resolve_ram_budget(in);
    check(p.applied, "64G multi-model applied");
    check(p.ram_reserve_mib == 13108, "64G multi reserve");
    check(p.ram_floor_mib == 13108, "64G multi floor");
    check(p.model_cache_mib == 65536 - 13108, "64G multi model_cache_mib == total - floor");
    check(p.unified_host_kv_mib == 52428 - 2500 - 30000, "64G multi unified host KV subtracts active + parked models");
    check(p.conversation_cache_mib == p.unified_host_kv_mib, "64G multi conv cache matches unified host KV");
}

void test_explicit_conv_cache_zero_honored() {
    RamBudgetInput in{};
    in.total_ram_bytes = 64ull << 30;
    in.ram_utilization = 0.80;
    in.conversation_cache_mib = 0;
    in.conversation_cache_mib_given = true;
    in.checkpoint_pool_mib = 512;
    in.checkpoint_pool_mib_given = true;
    const RamBudgetPlan p = resolve_ram_budget(in);
    check(p.applied, "explicit override still applies ram_reserve");
    check(p.ram_reserve_mib == 13108, "reserve computed");
    check(p.conversation_cache_mib == 0, "explicit --conversation-cache-mib 0 stays OFF");
    check(p.checkpoint_pool_mib == 512, "explicit --checkpoint-pool-mib honored");
}

void test_small_container_floor_clamps() {
    RamBudgetInput in{};
    in.total_ram_bytes = 4ull << 30;  // 4096 MiB container
    in.ram_utilization = 0.90;
    in.multi_model_count = 2;
    const RamBudgetPlan p = resolve_ram_budget(in);
    check(p.applied, "4G container applied");
    check(p.ram_reserve_mib == 2048, "hard 2048 MiB OS safety floor wins over 10%");
    check(p.usable_ram_mib == 2048, "usable = total - floor");
    check(p.ram_floor_mib == 2048, "hotswap floor = 2048 (no +1024 double subtraction)");
    check(p.model_cache_mib == 2048, "hotswap budget = 4096 - 2048");
    check(p.conversation_cache_mib == 2048, "conv cache gets 100% of remaining usable RAM (2048 MiB)");
    check(p.checkpoint_pool_mib == 256, "checkpoint pool clamped to cap 256");
}

void test_tiny_container_below_floor() {
    RamBudgetInput in{};
    in.total_ram_bytes = 1024ull << 20;  // 1024 MiB
    in.ram_utilization = 0.80;
    in.multi_model_count = 2;
    const RamBudgetPlan p = resolve_ram_budget(in);
    check(p.applied, "tiny container applied");
    check(p.ram_reserve_mib == 1024, "reserve clamped to total");
    check(p.usable_ram_mib == 0, "usable is 0 when total <= floor");
    check(p.conversation_cache_mib == 0, "no conv cache when usable is 0");
    check(p.model_cache_mib == 0, "no model cache when total <= floor");
}

void test_huge_host_upper_caps() {
    RamBudgetInput in{};
    in.total_ram_bytes = 512ull << 30;  // 512 GiB
    in.ram_utilization = 0.85;
    const RamBudgetPlan p = resolve_ram_budget(in);
    check(p.applied, "512G applied");
    check(p.conversation_cache_mib == (int64_t) p.usable_ram_mib, "unified host KV not capped at legacy 64 GiB");
    check(p.checkpoint_pool_mib == (int64_t) kAutoCheckpointPoolMaxMiB, "checkpoint pool capped at 16 GiB");
}

void test_paged_cache_split_scales_without_4g_2g_caps() {
    // 96 GiB host with ~91 GiB conversation cache budget: meta_b scales to 25% (~22.75 GiB),
    // pool_b gets 75% (~68.25 GiB), boundary_b gets 25% of pool_b (~17 GiB) - no legacy 4 GiB / 2 GiB caps.
    const uint64_t total_91g = 91ull << 30;
    const PagedCacheSplit s91 = compute_paged_cache_split(total_91g);
    check(s91.meta_bytes == total_91g / 4, "91G meta_bytes = 25% (no 4 GiB cap)");
    check(s91.pool_bytes == total_91g - s91.meta_bytes, "91G pool_bytes = 75%");
    check(s91.boundary_bytes == s91.pool_bytes / 4, "91G boundary_bytes = 25% of pool (no 2 GiB cap)");

    // Small 1 GiB budget respects 512 MiB floor.
    const uint64_t total_1g = 1ull << 30;
    const PagedCacheSplit s1 = compute_paged_cache_split(total_1g);
    check(s1.meta_bytes == (512ull << 20), "1G meta_bytes honors 512 MiB floor");
    check(s1.pool_bytes == (512ull << 20), "1G pool_bytes gets remainder");

    // Tiny 256 MiB budget clamps meta_bytes to total.
    const PagedCacheSplit s_tiny = compute_paged_cache_split(256ull << 20);
    check(s_tiny.meta_bytes == (256ull << 20), "256M meta_bytes clamped to total");
    check(s_tiny.pool_bytes == 0, "256M pool_bytes is 0");
}

void test_unset_or_unknown_ram() {
    RamBudgetInput in{};
    in.total_ram_bytes = 0;
    in.ram_utilization = 0.80;
    in.ram_reserve_mib = 2048;
    const RamBudgetPlan p = resolve_ram_budget(in);
    check(!p.applied, "unknown total_ram_bytes does not apply");
    check(p.ram_reserve_mib == 2048, "default reserve preserved");
    check(p.conversation_cache_mib == 0, "default conv cache preserved");
}

void test_96g_95pct_unified_watermark() {
    RamBudgetInput in{};
    in.total_ram_bytes = 96ull << 30;  // 98304 MiB
    in.ram_utilization = 0.95;
    in.multi_model_count = 2;
    const RamBudgetPlan p = resolve_ram_budget(in);
    check(p.applied, "96G 95% applied");
    check(p.ram_reserve_mib == 4916, "96G 95% reserve = 4916 MiB");
    check(p.ram_floor_mib == 4916, "96G 95% unified floor = 4916 MiB");
    check(p.model_cache_mib == 93388, "96G 95% model_cache_mib = 93388 MiB");
    check(p.usable_ram_mib == 93388, "96G 95% usable = 93388 MiB");
}

}  // namespace

int main() {
    test_validation();
    test_64g_single_model();
    test_64g_multi_model();
    test_explicit_conv_cache_zero_honored();
    test_small_container_floor_clamps();
    test_tiny_container_below_floor();
    test_huge_host_upper_caps();
    test_paged_cache_split_scales_without_4g_2g_caps();
    test_unset_or_unknown_ram();
    test_96g_95pct_unified_watermark();
    {
        RamBudgetInput in{};
        in.total_ram_bytes = 64ull << 30;
        in.ram_utilization = 0.95;
        in.active_model_ram_mib = 20000;
        in.claim_reserved_ram = false;
        const RamBudgetPlan off = resolve_ram_budget(in);
        check(off.reserved_kv_pool_mib == 0, "opt-in default keeps reserved_kv_pool_mib == 0");

        in.claim_reserved_ram = true;
        in.rlimit_memlock_bytes = 0;
        const RamBudgetPlan touch = resolve_ram_budget(in);
        check(touch.reserved_kv_pool_mib == (int64_t) touch.usable_ram_mib - 20000, "claims remaining usable headroom");
        check(!touch.use_mlock && touch.mlock_fallback_touch_only, "low RLIMIT_MEMLOCK falls back to touch-only");

        in.rlimit_memlock_bytes = UINT64_MAX;
        const RamBudgetPlan locked = resolve_ram_budget(in);
        check(locked.use_mlock && !locked.mlock_fallback_touch_only, "sufficient RLIMIT_MEMLOCK enables mlock");

        in.active_model_ram_mib = 999999;
        const RamBudgetPlan full = resolve_ram_budget(in);
        check(full.reserved_kv_pool_mib == 0, "oversized active model clamps pool to 0");
        check(full.ram_reserve_mib == touch.ram_reserve_mib, "OS safety reserve is never reduced");
    }
    if (g_failed > 0) {
        std::fprintf(stderr, "%d test(s) failed\n", g_failed);
        return 1;
    }
    std::printf("ram_budget_test: all tests passed\n");
    return 0;
}
