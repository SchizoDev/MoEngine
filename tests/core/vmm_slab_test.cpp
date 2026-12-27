// tests/core/vmm_slab_test.cpp - VmmSlab: stable virtual address across unmap/remap, 128 MiB granule alignment,
// shed/map accounting, partial shed + reload integrity, and graceful refusal/rollback.  Needs a CUDA device; skips (77)
// without one.
#include "moengine/core/residency_ladder.hpp"
#include "moengine/core/vmm.hpp"
#include "moengine/core/vmm_slab.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

constexpr uint64_t G = moengine::core::kShedGranuleBytes;

uint8_t pattern(uint64_t granule, uint64_t i) { return (uint8_t) ((granule * 73u + i * 131u + 7u) & 0xffu); }

bool write_pattern(moengine::core::VmmSlab& slab, size_t granule, uint64_t bytes) {
    std::vector<uint8_t> h((size_t) bytes);
    for (uint64_t i = 0; i < bytes; ++i) h[(size_t) i] = pattern(granule, i);
    return cudaMemcpy(slab.data() + (uint64_t) granule * G, h.data(), (size_t) bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

bool read_check(const moengine::core::VmmSlab& slab, size_t granule, uint64_t bytes) {
    std::vector<uint8_t> h((size_t) bytes);
    if (cudaMemcpy(h.data(), slab.data() + (uint64_t) granule * G, (size_t) bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    for (uint64_t i = 0; i < bytes; ++i)
        if (h[(size_t) i] != pattern(granule, i)) return false;
    return true;
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        (void) cudaGetLastError();
        std::puts("no CUDA device: skipped");
        return 77;
    }
    using moengine::core::VmmSlab;
    const uint64_t gran = moengine::core::vmm::granularity();
    const bool vmm = moengine::core::vmm::supported() && gran > 0 && G % gran == 0;

    if (!vmm) {
        // Fallback path: plain cudaMalloc, never sheddable, and shed/map refuse cleanly.
        VmmSlab slab;
        std::string err;
        check(slab.open(G + 4096, err), "fallback open allocates a plain slab");
        check(!slab.using_vmm() && slab.sheddable_bytes() == 0, "fallback reports no sheddable bytes");
        check(slab.capacity() == G + 4096 && slab.mapped_bytes() == G + 4096 && slab.shed_bytes() == 0,
              "fallback accounting is the plain allocation");
        check(slab.data() != nullptr && slab.granule_mapped(0) == false, "fallback has a base and no granules");
        check(slab.shed(G, err) == 0 && !err.empty(), "fallback refuses a shed");
        check(slab.map(G, err) == 0 && !err.empty(), "fallback refuses a map");
        slab.release();
        check(slab.data() == nullptr && slab.capacity() == 0, "fallback release clears the slab");
        std::printf(fails == 0 ? "vmm_slab_test: fallback ok\n" : "vmm_slab_test: %d failures\n", fails);
        return fails == 0 ? 0 : 1;
    }

    // ---- open: 128 MiB granule rounding and full mapping
    VmmSlab slab;
    std::string err;
    const uint64_t want = 3 * G + 12345;
    check(slab.open(want, err), "open reserves and maps the rounded range");
    const uint64_t cap = 4 * G;
    check(slab.using_vmm() && slab.capacity() == cap, "capacity rounds up to whole 128 MiB granules");
    check(slab.mapped_bytes() == cap && slab.shed_bytes() == 0 && slab.sheddable_bytes() == cap,
          "every granule is mapped after open");
    check(slab.data() != nullptr && slab.granule_mapped(0) && slab.granule_mapped(3) && !slab.granule_mapped(4),
          "granule_mapped reports the mapped prefix");
    uint8_t* const base = slab.data();

    // ---- write patterns, shed the tail, verify the kept prefix and stable VA
    check(write_pattern(slab, 0, 64 * 1024) && write_pattern(slab, 2, 64 * 1024), "write patterns into the slab");
    check(slab.shed(2 * G, err) == 2 * G, "shed two granules");
    check(slab.data() == base, "the base VA does not move across shed");
    check(slab.mapped_bytes() == 2 * G && slab.shed_bytes() == 2 * G && slab.sheddable_bytes() == 2 * G,
          "shed accounting matches the unmapped tail");
    check(slab.granule_mapped(0) && slab.granule_mapped(1) && !slab.granule_mapped(2) && !slab.granule_mapped(3),
          "the tail granules are unmapped");
    check(read_check(slab, 0, 64 * 1024), "the kept prefix is intact after a shed");

    // ---- map back: capped to what is shed, VA stable, reloaded bytes are writable
    check(slab.map(10 * G, err) == 2 * G, "map caps at the sheddable granules");
    check(slab.data() == base, "the base VA does not move across map");
    check(slab.mapped_bytes() == cap && slab.shed_bytes() == 0 && slab.sheddable_bytes() == cap,
          "mapped bytes return to capacity");
    check(slab.granule_mapped(2) && slab.granule_mapped(3), "the shed tail is mapped again");
    check(slab.map(G, err) == 0, "mapping with nothing shed moves nothing");
    // partial shed + reload integrity: reload granule 2 from its source pattern, then read it back
    check(slab.shed(G, err) == G && !slab.granule_mapped(3) && slab.granule_mapped(2), "partial shed unmaps one granule");
    check(slab.map(G, err) == G, "partial map restores one granule");
    check(write_pattern(slab, 2, 64 * 1024) && read_check(slab, 2, 64 * 1024),
          "the remapped granule holds reloaded bytes at the same address");
    check(read_check(slab, 0, 64 * 1024), "the earlier granules are unchanged through a partial round");

    // ---- fractional asks round down to whole granules; over-asks stop at what is mapped
    check(slab.shed(G - 1, err) == 0 && slab.mapped_bytes() == cap, "a sub-granule shed moves nothing");
    check(slab.shed(10 * G, err) == cap && slab.mapped_bytes() == 0 && slab.shed_bytes() == cap && slab.sheddable_bytes() == 0,
          "a shed past the slab unmaps every mapped granule");
    check(slab.shed(G, err) == 0, "shedding an empty slab moves nothing");
    check(slab.map(10 * G, err) == cap && slab.mapped_bytes() == cap && slab.shed_bytes() == 0,
          "map restores the whole slab");

    // ---- graceful refusal/rollback: refusals leave the slab intact
    check(!slab.open(0, err) && slab.data() == nullptr, "open(0) is refused without a slab");
    check(slab.shed(G, err) == 0 && !err.empty(), "shed on a released slab is refused");
    check(slab.map(G, err) == 0 && !err.empty(), "map on a released slab is refused");
    std::string huge_err;
    VmmSlab huge;
    const uint64_t giant = (1ull << 60);   // far beyond any card: both VMM and cudaMalloc must fail cleanly
    check(!huge.open(giant, huge_err), "an impossible slab size fails cleanly");
    check(huge.data() == nullptr && huge.capacity() == 0 && !huge.using_vmm(), "a failed open leaves no slab");
    check(cudaGetLastError() == cudaSuccess, "no sticky CUDA error after refusals");

    slab.release();
    check(slab.data() == nullptr && slab.capacity() == 0 && slab.mapped_bytes() == 0 && !slab.using_vmm(),
          "release resets the slab");
    std::printf(fails == 0 ? "vmm_slab_test: ok\n" : "vmm_slab_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
