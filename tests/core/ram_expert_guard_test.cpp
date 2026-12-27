// tests/core/ram_expert_guard_test.cpp - CPU-only checks for the expert-tier RAM planning reserve (#153) and the
// WAKE restore pre-check (#150): pure arithmetic from core/ram_load.hpp, no GPU, file, or model.
#include "moengine/core/ram_load.hpp"
#include "moengine/program/options.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

using namespace moengine::core;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
uint64_t mib(uint64_t n) { return n << 20; }
uint64_t gib(uint64_t n) { return n << 30; }
}  // namespace

int run_ram_expert_guard_test() {
    // ---- #153: conversation cache + serving guard floor in RAM expert tier planning ----------------
    // Matching program/serve parking admission: floor = max(conversation-cache-min-free-mib, ram reserve, disk
    // tier's ram reserve + 1 GiB when explicitly enabled).
    check(conversation_cache_guard_floor(mib(2048), mib(2560), false) == mib(2560),
          "min-free floor wins over a lower RAM reserve");
    check(conversation_cache_guard_floor(mib(4096), mib(2560), false) == mib(4096),
          "higher RAM reserve is the conversation cache floor");
    check(conversation_cache_guard_floor(mib(2048), 0, false) == mib(2048),
          "RAM guard floor applies even with zero min-free");
    check(conversation_cache_guard_floor(0, 0, false) == 0,
          "guard off with no min-free leaves no floor");
    check(conversation_cache_guard_floor(mib(2048), mib(2560), true) == gib(3),
          "disk tier keeps 1 GiB above the RAM reserve when that exceeds min-free");
    check(conversation_cache_guard_floor(mib(4096), mib(2560), true) == gib(5),
          "disk tier adds 1 GiB to a higher RAM reserve");
    check(conversation_cache_guard_floor(mib(2048), mib(5120), true) == mib(5120),
          "min-free above the disk floor still wins");

    // No conversation cache: planning reserve is exactly --ram-reserve-mib (even if min-free/disk are set).
    for (uint64_t base : {uint64_t{0}, mib(1024), mib(2048), mib(8192)})
        for (uint64_t min_free : {uint64_t{0}, mib(2560), mib(4096)})
            for (bool disk : {false, true})
                check(tier_ram_plan_reserve(base, 0, min_free, disk) == base,
                      "conversation cache off leaves the RAM reserve unchanged");

    // Enabled cache N: plan against N + guard floor.
    check(tier_ram_plan_reserve(mib(2048), mib(2560), mib(2560), false) == mib(5120),
          "default reference case: 2048 reserve + 2560 cache + 2560 floor = 5120");
    check(tier_ram_plan_reserve(mib(8192), mib(2560), mib(2560), false) == mib(10752),
          "higher RAM reserve is kept beside the full conversation cache");
    check(tier_ram_plan_reserve(mib(2048), mib(1024), mib(4096), false) == mib(5120),
          "higher conversation cache min-free floor is kept beside the cache");
    check(tier_ram_plan_reserve(mib(2048), mib(1024), mib(2560), true) == mib(4096),
          "explicit disk cache adds its 1 GiB disk floor to the cache reserve");
    check(tier_ram_plan_reserve(mib(0), mib(2560), mib(2560), false) == mib(5120),
          "guard off still accounts for the conversation cache floor when cache is enabled");

    // Post-planning shortfall warning threshold: below N + guard floor, never when off or telemetry unknown.
    check(!conversation_cache_ram_short(mib(1), mib(2048), 0, mib(2560), false),
          "no warning when the conversation cache is off");
    check(!conversation_cache_ram_short(0, mib(2048), mib(2560), mib(2560), false),
          "unknown RAM reading does not warn");
    check(conversation_cache_ram_short(mib(5119), mib(2048), mib(2560), mib(2560), false),
          "one MiB below the planned reserve is short");
    check(!conversation_cache_ram_short(mib(5120), mib(2048), mib(2560), mib(2560), false),
          "exactly the cache plus guard floor is not short");

    {   // The CLI options flow through the same helper: --ram-reserve-mib / --conversation-cache-mib /
        // --conversation-cache-min-free-mib, with the disk tier only if explicitly enabled (never by default).
        moengine::program::CommonOptions o;
        o.ram_reserve_mib = 2048;
        o.conversation_cache_mib = 0;
        check(moengine::program::tier_plan_reserve_bytes(o) == mib(2048),
              "options helper leaves --ram-reserve-mib unchanged without a conversation cache");
        o.conversation_cache_mib = 2560;
        check(moengine::program::tier_plan_reserve_bytes(o) == mib(5120),
              "options helper accounts for conversation cache + guard floor");
        o.ram_reserve_mib = 4096;
        check(moengine::program::tier_plan_reserve_bytes(o) == mib(6656),
              "options helper keeps the higher RAM reserve beside the cache");
        o.conversation_cache_mib = 0;
        check(moengine::program::tier_plan_reserve_bytes(o) == mib(4096),
              "options helper returns the base reserve when the cache is off");
        o.conversation_cache_mib = 1024;
        o.conversation_cache_disk_mib = 1;
        check(moengine::program::tier_plan_reserve_bytes(o) == mib(1024 + 4096 + 1024),
              "options helper matches the explicit disk tier floor only when it is on");
    }

    // ---- #150: WAKE shed-RAM restore pre-check ---------------------------------------------------
    // Required = read_bytes + configured reserve + 512 MiB safety margin.
    const uint64_t marg = kWakeRamRestoreMarginBytes;
    check(marg == mib(512), "WAKE restore safety margin is 512 MiB");
    {
        const uint64_t read = gib(78), reserve = mib(2048);
        const uint64_t required = read + reserve + marg;
        const WakeRamRestoreCheck ok = wake_ram_restore_check(required, read, reserve);
        check(ok.fits && ok.required_bytes == required,
              "WAKE accepted when available RAM covers restore + reserve + margin");
        check(ok.read_bytes == read && ok.reserve_bytes == reserve && ok.margin_bytes == marg,
              "WAKE check exposes its inputs");
        const WakeRamRestoreCheck exact = wake_ram_restore_check(required, read, reserve, marg);
        check(exact.fits, "WAKE accepted at the exact boundary");
        const WakeRamRestoreCheck one_short = wake_ram_restore_check(required - 1, read, reserve);
        check(!one_short.fits, "WAKE refused one byte short of restore + reserve + margin");
    }
    {
        // High-memory restore shape: 78 GiB shed experts, 2048 MiB reserve + 512 margin; only 60 GiB free.
        const uint64_t read = gib(78), reserve = mib(2048), avail = gib(60);
        const WakeRamRestoreCheck refused = wake_ram_restore_check(avail, read, reserve);
        check(!refused.fits && refused.required_bytes == read + reserve + marg,
              "WAKE refuses a restore larger than current available RAM");
        const std::string msg = wake_ram_refusal_message(refused);
        check(msg.rfind("WAKE refused:", 0) == 0 && msg.find("78.") != std::string::npos &&
                  msg.find("only 60.") != std::string::npos && msg.find("2048 MiB reserve") != std::string::npos &&
                  msg.find("512 MiB margin") != std::string::npos && msg.find("GiB required") != std::string::npos,
              "WAKE refusal diagnostic names need, available RAM, reserve and margin");
    }
    {
        const uint64_t read = gib(10), reserve = mib(2048);
        const WakeRamRestoreCheck unknown = wake_ram_restore_check(0, read, reserve);
        check(!unknown.fits, "WAKE fails closed when available RAM cannot be read");
        const std::string msg = wake_ram_refusal_message(unknown);
        check(msg.rfind("WAKE refused:", 0) == 0 && msg.find("unknown") != std::string::npos,
              "WAKE refusal for unknown RAM is explicit");
    }
    {
        const WakeRamRestoreCheck big = wake_ram_restore_check(std::numeric_limits<uint64_t>::max(),
                                                               std::numeric_limits<uint64_t>::max(),
                                                               std::numeric_limits<uint64_t>::max());
        check(big.required_bytes == std::numeric_limits<uint64_t>::max() && big.fits,
              "required byte sum saturates instead of overflowing");
    }
    {
        // With a conversation cache, the effective reserve (not just --ram-reserve-mib) protects parking on WAKE.
        const uint64_t reserve = tier_ram_plan_reserve(mib(2048), mib(2560), mib(2560), false);
        const uint64_t read = gib(20);
        check(!wake_ram_restore_check(mib(5120) + read, read, reserve).fits,
              "WAKE keeps the conversation cache reserve beside restored experts");
        check(wake_ram_restore_check(read + reserve + marg, read, reserve).fits,
              "WAKE accepts when the full effective reserve fits");
    }

    std::printf("ram_expert_guard_test: %d checks\n", checks);
    return 0;
}
