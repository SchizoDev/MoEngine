// tests/program/vram_budget_test.cpp - the routed experts' VRAM floor (--expert-cache-min-gib), the KV's ceiling
// (--kv-vram-max-gib) and the 16 GiB start recommendation.  Pure arithmetic: no GPU, no model.
#include "moengine/program/vram_budget.hpp"

#include <cstdio>
#include <limits>

using namespace moengine::program;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int main() {
    // GiB as bytes: a flag left out (0 or less) is off
    CHECK(gib_bytes(0.0) == 0);
    CHECK(gib_bytes(-1.0) == 0);
    CHECK(gib_bytes(1.0) == (1ull << 30));
    CHECK(gib_bytes(1.5) == (3ull << 29));
    CHECK(gib_bytes(8.0) == (8ull << 30));

    // the floor in slots: rounded up, never past the cache
    {
        const uint64_t mib = 1ull << 20;
        CHECK(floor_slots(8ull << 30, mib, 10000) == 8192);
        CHECK(floor_slots(8ull << 30, mib, 4096) == 4096);       // a card that holds less than the floor asks
        CHECK(floor_slots(3 * mib / 2, mib, 100) == 2);          // rounded up: a slot's bytes are whole
        CHECK(floor_slots(0, mib, 100) == 0);                    // the flag off
        CHECK(floor_slots(8ull << 30, 0, 100) == 0);             // no slot size known
        CHECK(floor_slots(8ull << 30, mib, 0) == 0);             // no cache
        CHECK(floor_slots(std::numeric_limits<uint64_t>::max(), 4, INT64_MAX) ==
              std::numeric_limits<uint64_t>::max() / 4 + 1);       // overflow-safe ceiling division
    }
    // the cache keeps the larger of the prompt chunk's floor and the operator's
    CHECK(floor_with_chunk(0, 0) == 0);
    CHECK(floor_with_chunk(300, 0) == 300);
    CHECK(floor_with_chunk(0, 8192) == 8192);
    CHECK(floor_with_chunk(300, 8192) == 8192);
    CHECK(floor_with_chunk(8192, 300) == 8192);

    // a KV pool's budget: the room the model leaves it, capped to the ceiling
    {
        const uint64_t room = 6ull << 30;
        CHECK(kv_pool_budget(room, 0.0) == room);          // no ceiling
        CHECK(kv_pool_budget(room, 4.0) == 4ull << 30);    // the ceiling bites
        CHECK(kv_pool_budget(room, 8.0) == room);          // a ceiling above the room changes nothing
        CHECK(kv_pool_budget(0, 4.0) == 0);
    }
    // the spare bytes an elastic KV may take: what the card leaves it, capped to the ceiling less what it backs already
    {
        CHECK(kv_spare_capped(1000, 0, 5000) == 1000);                 // no ceiling
        CHECK(kv_spare_capped(1000, 4096, 1024) == 1000);              // 3072 left, more than the card's spare
        CHECK(kv_spare_capped(1000, 4096, 3584) == 512);               // 512 left
        CHECK(kv_spare_capped(1000, 4096, 4096) == 0);                 // its ceiling reached: no grow
        CHECK(kv_spare_capped(1000, 4096, 8192) == 0);                 // already past it
        CHECK(kv_spare_capped(-256, 4096, 8192) == -256);              // a shortfall stays one (the shrink's arithmetic)
        CHECK(kv_spare_capped(1000, 0, 5000, true) == 0);              // explicit zero is a real cap
        CHECK(kv_spare_capped(1000, 0, 5000, false) == 1000);          // omitted remains uncapped
    }
    // a 16 GiB card at a very long context in many slots: the recommendation line's case
    {
        const uint64_t gib = 1ull << 30;
        CHECK(narrow_vram_oversubscribed(16 * gib - (16ull << 20), 131072, 9));
        CHECK(narrow_vram_oversubscribed(16 * gib - (16ull << 20), 262144, 64));
        CHECK(!narrow_vram_oversubscribed(16 * gib - (16ull << 20), 131072, 8));   // its slots still fit the cache
        CHECK(!narrow_vram_oversubscribed(16 * gib - (16ull << 20), 65536, 64));   // the context is short
        CHECK(!narrow_vram_oversubscribed(24 * gib, 262144, 64));                  // not a 16 GiB card
        CHECK(!narrow_vram_oversubscribed(0, 262144, 64));                         // the card's size is unknown
    }
    if (g_fail) return 1;
    std::printf("vram_budget_test: ok\n");
    return 0;
}
