// tests/program/kv_budget_test.cpp - host-only unified KV pool budget resolver tests (#69, #142).
#include "moengine/program/vram_budget.hpp"

#include <cstdio>
#include <cstring>
#include <limits>

namespace prog = moengine::program;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

int main() {
    constexpr uint64_t GiB = 1073741824ull;
    constexpr uint64_t MiB = 1048576ull;
    constexpr uint64_t U64Max = std::numeric_limits<uint64_t>::max();

    // 1. --gpu-memory-utilization mode (fill leftover VRAM up to fraction)
    {
        prog::KvBudgetInput in{};
        in.total_vram_bytes = 24 * GiB;
        in.non_kv_used_bytes = 14 * GiB;
        in.expert_cache_min_bytes = 2 * GiB;
        in.bytes_per_token = 65536;  // 64 KiB/tok
        in.gpu_memory_utilization = 0.90;  // 21.6 GiB target -> 5.6 GiB left for KV
        const auto plan = prog::resolve_kv_pool_budget(in);
        CHECK(std::strcmp(plan.binding_constraint, "gpu-memory-utilization") == 0);
        CHECK(plan.resolved_mib >= 5700 && plan.resolved_mib <= 5800);
        CHECK(plan.resolved_tokens > 0);
        CHECK(plan.limit_bytes == plan.resolved_bytes);
        CHECK(plan.byte_limit_bytes == plan.resolved_bytes);
        CHECK(plan.token_limit_bytes == U64Max);
        CHECK(plan.valid);
    }

    // 2. Legacy --kv-max-mib caps below gpu-memory-utilization.
    {
        prog::KvBudgetInput in{};
        in.total_vram_bytes = 24 * GiB;
        in.non_kv_used_bytes = 14 * GiB;
        in.bytes_per_token = 65536;
        in.gpu_memory_utilization = 0.90;
        in.kv_max_mib = 2048;
        const auto plan = prog::resolve_kv_pool_budget(in);
        CHECK(std::strcmp(plan.binding_constraint, "kv-max-mib") == 0);
        CHECK(plan.resolved_mib == 2048);
        CHECK(plan.limit_bytes == 2048 * MiB);
        CHECK(plan.byte_limit_bytes == 2048 * MiB);
        CHECK(plan.token_limit_bytes == U64Max);
    }

    // 3. A positive legacy token value implies presence and caps below --kv-max-mib.
    {
        prog::KvBudgetInput in{};
        in.total_vram_bytes = 24 * GiB;
        in.non_kv_used_bytes = 14 * GiB;
        in.bytes_per_token = 65536;  // 64 KiB/tok -> 16384 tokens = 1024 MiB
        in.kv_max_mib = 2048;
        in.kv_max_tokens = 16384;
        const auto plan = prog::resolve_kv_pool_budget(in);
        CHECK(std::strcmp(plan.binding_constraint, "kv-max-tokens") == 0);
        CHECK(plan.resolved_tokens == 16384);
        CHECK(plan.resolved_bytes == 1024 * MiB);
        CHECK(plan.limit_bytes == 1024 * MiB);
        CHECK(plan.byte_limit_bytes == 2048 * MiB);
        CHECK(plan.token_limit_bytes == 1024 * MiB);
    }

    // 4. Canonical bytes retain sub-MiB precision and the future limit.
    {
        prog::KvBudgetInput in{};
        in.free_room_bytes = 8 * MiB;
        in.bytes_per_token = 1000;
        in.kv_max_bytes = 12345;
        in.kv_max_bytes_given = true;
        const auto plan = prog::resolve_kv_pool_budget(in);
        CHECK(plan.resolved_bytes == 12345);
        CHECK(plan.limit_bytes == 12345);
        CHECK(plan.byte_limit_bytes == 12345);
        CHECK(plan.token_limit_bytes == U64Max);
        CHECK(plan.resolved_tokens == 12);
        CHECK(std::strcmp(plan.binding_constraint, "kv-max-mib") == 0);
    }

    // 5. Explicit zero is different from an omitted cap, for both cap kinds.
    {
        prog::KvBudgetInput in{};
        in.free_room_bytes = 4 * MiB;
        in.bytes_per_token = 1024;
        const auto omitted = prog::resolve_kv_pool_budget(in);
        CHECK(omitted.resolved_bytes == 4 * MiB);
        CHECK(omitted.limit_bytes == U64Max);
        CHECK(std::strcmp(omitted.binding_constraint, "auto") == 0);

        in.kv_max_bytes_given = true;  // value remains zero
        const auto bytes_zero = prog::resolve_kv_pool_budget(in);
        CHECK(bytes_zero.resolved_bytes == 0 && bytes_zero.limit_bytes == 0);
        CHECK(bytes_zero.resolved_tokens == 0);
        CHECK(std::strcmp(bytes_zero.binding_constraint, "kv-max-mib") == 0);

        in = prog::KvBudgetInput{};
        in.free_room_bytes = 4 * MiB;
        in.bytes_per_token = 1024;
        in.kv_max_tokens_given = true;  // value remains zero
        const auto tokens_zero = prog::resolve_kv_pool_budget(in);
        CHECK(tokens_zero.resolved_bytes == 0 && tokens_zero.limit_bytes == 0);
        CHECK(tokens_zero.resolved_tokens == 0);
        CHECK(std::strcmp(tokens_zero.binding_constraint, "kv-max-tokens") == 0);
    }

    // 6. Zero current room is not replaced by a positive cap; an unspecified room is different.
    {
        prog::KvBudgetInput unknown{};
        unknown.bytes_per_token = 100;
        unknown.kv_max_bytes = MiB;
        unknown.kv_max_bytes_given = true;
        const auto unmeasured = prog::resolve_kv_pool_budget(unknown);
        CHECK(unmeasured.resolved_bytes == MiB && unmeasured.limit_bytes == MiB);

        prog::KvBudgetInput in{};
        in.free_room_bytes = 0;
        in.free_room_given = true;
        in.bytes_per_token = 100;
        in.kv_max_bytes = MiB;
        in.kv_max_bytes_given = true;
        const auto plan = prog::resolve_kv_pool_budget(in);
        CHECK(plan.resolved_bytes == 0);
        CHECK(plan.limit_bytes == MiB);
        CHECK(plan.resolved_tokens == 0);
    }

    // 7. Zero bytes/token cannot translate a positive token cap; explicit zero needs no geometry.
    {
        prog::KvBudgetInput in{};
        in.free_room_bytes = MiB;
        in.kv_max_tokens = 10;
        in.kv_max_tokens_given = true;
        const auto invalid = prog::resolve_kv_pool_budget(in);
        CHECK(!invalid.valid && invalid.error != nullptr);
        CHECK(invalid.resolved_tokens == 0);

        in = prog::KvBudgetInput{};
        in.free_room_bytes = MiB;
        in.fixed_bytes = 128;
        in.kv_max_tokens_given = true;
        const auto zero = prog::resolve_kv_pool_budget(in);
        CHECK(zero.valid);
        CHECK(zero.resolved_bytes == 128 && zero.limit_bytes == 128);
        CHECK(zero.resolved_tokens == 0);
    }

    // 8. Fixed KV overhead is excluded from the per-token count, and token caps include it.
    {
        prog::KvBudgetInput in{};
        in.free_room_bytes = 10000;
        in.fixed_bytes = 1000;
        in.bytes_per_token = 100;
        in.kv_max_tokens = 20;
        in.kv_max_tokens_given = true;
        const auto plan = prog::resolve_kv_pool_budget(in);
        CHECK(plan.valid);
        CHECK(plan.resolved_bytes == 3000 && plan.limit_bytes == 3000);
        CHECK(plan.byte_limit_bytes == U64Max);
        CHECK(plan.token_limit_bytes == 3000);
        CHECK(plan.resolved_tokens == 20);
    }

    // 9. Legacy MiB shifts and token multiplications saturate instead of wrapping.
    {
        prog::KvBudgetInput in{};
        in.free_room_bytes = 16;
        in.bytes_per_token = 1;
        in.kv_max_mib = INT64_MAX;
        const auto shift = prog::resolve_kv_pool_budget(in);
        CHECK(shift.valid && shift.resolved_bytes == 16);

        in = prog::KvBudgetInput{};
        in.free_room_bytes = 100;
        in.fixed_bytes = 10;
        in.bytes_per_token = U64Max;
        in.kv_max_tokens = INT64_MAX;
        in.kv_max_tokens_given = true;
        const auto multiply = prog::resolve_kv_pool_budget(in);
        CHECK(multiply.valid && multiply.resolved_bytes == 100);
        CHECK(multiply.limit_bytes == U64Max);
    }

    // 10. Reserved-byte addition cannot overflow, and an unrepresentable token result is invalid.
    {
        prog::KvBudgetInput in{};
        in.total_vram_bytes = 100;
        in.non_kv_used_bytes = 80;
        in.expert_cache_min_bytes = 30;
        in.free_room_bytes = 1000;
        in.gpu_memory_utilization = 0.90;
        const auto reserved = prog::resolve_kv_pool_budget(in);
        CHECK(reserved.valid && reserved.resolved_bytes == 0 && reserved.limit_bytes == 0);

        in = prog::KvBudgetInput{};
        in.free_room_bytes = U64Max;
        in.bytes_per_token = 1;
        const auto tokens = prog::resolve_kv_pool_budget(in);
        CHECK(!tokens.valid && tokens.error != nullptr);
        CHECK(tokens.resolved_tokens == INT64_MAX);
    }

    // 11. Post-session VRAM accounting does not double-count already-allocated KV bytes.
    {
        const uint64_t total_b = 24 * GiB;
        const uint64_t weights_b = 10 * GiB;
        const uint64_t current_kv = 2 * GiB;
        const uint64_t reserve = 1 * GiB;
        const uint64_t free_after_sessions = total_b - weights_b - current_kv;  // 12 GiB

        const uint64_t non_kv = prog::post_session_non_kv_used_bytes(total_b, free_after_sessions, current_kv, reserve);
        CHECK(non_kv == weights_b + reserve);  // 11 GiB, not 13 GiB

        const uint64_t kv_room = prog::post_session_kv_room_bytes(free_after_sessions, current_kv, reserve);
        CHECK(kv_room == 13 * GiB);  // 11 GiB remaining spare + 2 GiB already allocated

        // Encroachment into reserve: free_b < reserve reduces total KV room below current_kv.
        const uint64_t encroached_room = prog::post_session_kv_room_bytes(512 * MiB, current_kv, reserve);
        CHECK(encroached_room == current_kv - 512 * MiB);

        prog::KvBudgetOptions opts{};
        opts.gpu_memory_utilization = 0.90;  // target = 21.6 GiB -> 10.6 GiB total KV ceiling
        auto in = prog::kv_budget_input(opts);
        in.total_vram_bytes = total_b;
        in.non_kv_used_bytes = non_kv;
        in.bytes_per_token = 65536;
        in.free_room_bytes = kv_room;
        in.free_room_given = true;
        const auto plan = prog::resolve_kv_pool_budget(in);
        CHECK(plan.valid);
        // 10.6 GiB ceiling minus 2 GiB backed leaves 8.6 GiB spare (not 6.6 GiB from double-counting).
        const int64_t spare = prog::kv_spare_capped((int64_t) (11 * GiB), plan.byte_limit_bytes, current_kv, true);
        CHECK(spare > (int64_t) (8 * GiB) && spare < (int64_t) (9 * GiB));
        CHECK(prog::check_kv_budget_fit(opts, plan, current_kv, 32768).ok);
    }

    // 12. Early refusal and mixed slot geometry checks (byte cap, token cap, zero/omitted caps).
    {
        // Mixed slot geometries: slot 0 (1024 fixed + 4096*64) + slot 1 (512 fixed + 2048*128).
        const uint64_t fixed = 1024 + 512;
        const uint64_t variable = 4096 * 64 + 2048 * 128;
        const int64_t total_tokens = 4096 + 2048;

        prog::KvBudgetOptions byte_opts{};
        byte_opts.kv_max_bytes = fixed + variable - 1;
        byte_opts.kv_max_bytes_given = true;
        auto in = prog::kv_budget_input(byte_opts);
        in.fixed_bytes = fixed;
        in.bytes_per_token = variable / (uint64_t) total_tokens;
        in.free_room_bytes = 64 * MiB;
        in.free_room_given = true;
        const auto byte_plan = prog::resolve_kv_pool_budget(in);
        const auto byte_fit = prog::check_kv_budget_fit(byte_opts, byte_plan, fixed + variable, total_tokens);
        CHECK(!byte_fit.ok && byte_fit.too_many_bytes && !byte_fit.too_many_tokens);

        prog::KvBudgetOptions tok_opts{};
        tok_opts.kv_max_tokens = total_tokens - 1;
        tok_opts.kv_max_tokens_given = true;
        auto tin = prog::kv_budget_input(tok_opts);
        tin.fixed_bytes = fixed;
        tin.bytes_per_token = variable / (uint64_t) total_tokens;
        tin.free_room_bytes = 64 * MiB;
        tin.free_room_given = true;
        const auto tok_plan = prog::resolve_kv_pool_budget(tin);
        const auto tok_fit = prog::check_kv_budget_fit(tok_opts, tok_plan, fixed + variable, total_tokens);
        CHECK(!tok_fit.ok && !tok_fit.too_many_bytes && tok_fit.too_many_tokens);

        prog::KvBudgetOptions zero_opts{};
        zero_opts.kv_max_bytes = 0;
        zero_opts.kv_max_bytes_given = true;
        auto zin = prog::kv_budget_input(zero_opts);
        zin.free_room_bytes = 64 * MiB;
        zin.free_room_given = true;
        const auto zero_plan = prog::resolve_kv_pool_budget(zin);
        CHECK(!prog::check_kv_budget_fit(zero_opts, zero_plan, 1, 0).ok);
        CHECK(prog::check_kv_budget_fit(zero_opts, zero_plan, 0, 0).ok);

        prog::KvBudgetOptions omitted_opts{};
        auto oin = prog::kv_budget_input(omitted_opts);
        oin.free_room_bytes = 64 * MiB;
        oin.free_room_given = true;
        const auto omitted_plan = prog::resolve_kv_pool_budget(oin);
        CHECK(prog::check_kv_budget_fit(omitted_opts, omitted_plan, fixed + variable, total_tokens).ok);
    }

    if (failures != 0) return 1;
    std::printf("kv_budget_test: PASS\n");
    return 0;
}
