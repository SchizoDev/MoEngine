// Host-only option foundation tests: presence bits, unresolved context, and the last KV cap flag's value.
#include "moengine/program/options.hpp"

#include <cstdio>

namespace prog = moengine::program;

int main() {
    prog::CommonOptions o;
    if (o.max_context != 0 || o.max_context_given || o.max_context_resolved ||
        o.max_running_given || o.kv_max_tokens_given || o.kv_max_bytes_given) {
        std::fprintf(stderr, "options_test: presence bits must start omitted and context unresolved\n");
        return 1;
    }

    prog::set_kv_cap_mib(o, 2048);
    prog::set_kv_cap_gib(o, 1.5);       // the later GiB alias replaces the earlier MiB value
    if (!o.kv_max_bytes_given || o.kv_max_bytes != 1536ull * 1048576ull ||
        o.kv_max_mib != 1536 || o.kv_vram_max_gib != 1.5) {
        std::fprintf(stderr, "options_test: GiB did not replace MiB cap\n");
        return 1;
    }

    prog::set_kv_cap_mib(o, 0);         // explicit zero clears every view, including the legacy GiB view
    if (!o.kv_max_bytes_given || o.kv_max_bytes != 0 || o.kv_max_mib != 0 || o.kv_vram_max_gib != 0.0) {
        std::fprintf(stderr, "options_test: explicit zero did not clear the cap\n");
        return 1;
    }

    prog::set_kv_cap_gib(o, 0.5);
    prog::set_kv_cap_mib(o, 1024);      // the later MiB alias wins in the other order too
    if (o.kv_max_bytes != 1024ull * 1048576ull || o.kv_max_mib != 1024 || o.kv_vram_max_gib != 1.0) {
        std::fprintf(stderr, "options_test: MiB did not replace GiB cap\n");
        return 1;
    }

    prog::set_kv_cap_gib(o, 0.0);
    if (o.kv_max_bytes != 0 || o.kv_max_mib != 0 || o.kv_vram_max_gib != 0.0) {
        std::fprintf(stderr, "options_test: zero GiB did not clear the cap\n");
        return 1;
    }

    o.expert_cache_min_gib = 2.5;
    o.kv_max_tokens = 0;
    o.kv_max_tokens_given = true;
    const prog::KvBudgetOptions forwarded = prog::kv_budget_options(o);
    if (!prog::kv_budget_constrained(forwarded) || !forwarded.kv_max_bytes_given || forwarded.kv_max_bytes != 0 ||
        !forwarded.kv_max_tokens_given || forwarded.kv_max_tokens != 0 ||
        forwarded.expert_cache_min_gib != 2.5) {
        std::fprintf(stderr, "options_test: canonical budget forwarding lost presence or values\n");
        return 1;
    }
    const prog::KvBudgetInput input = prog::kv_budget_input(forwarded);
    if (!input.kv_max_bytes_given || input.kv_max_bytes != 0 || input.expert_cache_min_bytes != (5ull * 1073741824ull) / 2) {
        std::fprintf(stderr, "options_test: budget input conversion changed explicit zero or expert floor\n");
        return 1;
    }

    prog::set_kv_cap_mib(o, INT64_MAX);
    if (!o.kv_max_bytes_given || o.kv_max_bytes != std::numeric_limits<uint64_t>::max()) {
        std::fprintf(stderr, "options_test: MiB shift overflowed\n");
        return 1;
    }

    std::printf("options_test: PASS\n");
    return 0;
}
