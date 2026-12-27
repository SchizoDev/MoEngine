// include/moengine/core/vmm_slab.hpp - a reusable device slab backed by a stable virtual address range whose tail
// granules can be unmapped (L2/L3 shedding) and mapped back without moving every pointer into it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace moengine::core {

/// A device allocation over one reserved virtual address range (moengine/core/vmm.hpp).  The base address never changes
/// across shed()/map(), so captured CUDA graphs and weight descriptors that point into the slab stay valid.  Without
/// virtual memory management (or when the 128 MiB shedding granule is not a multiple of the device granularity) the
/// slab falls back to one cudaMalloc allocation and is never sheddable.
class VmmSlab {
public:
    VmmSlab() = default;
    ~VmmSlab();
    VmmSlab(const VmmSlab&) = delete;
    VmmSlab& operator=(const VmmSlab&) = delete;

    /// Reserves `ResidencyLadder::granule_up(bytes)` of address space in 128 MiB granules and backs every granule now
    /// (read/write on `device`).  False with `err` when neither VMM nor a plain allocation can provide `bytes`.
    bool open(uint64_t bytes, std::string& err, int device = 0);

    /// Stable base address of the reserved range (null before open() or after release()).
    uint8_t* data() const { return base_; }
    /// The reserved bytes (VMM: a whole number of 128 MiB granules) or the allocated bytes in fallback mode.
    uint64_t capacity() const { return capacity_; }
    /// The bytes currently backed by physical memory.
    uint64_t mapped_bytes() const { return mapped_bytes_; }
    /// The bytes unmapped by shed() and not yet mapped back.
    uint64_t shed_bytes() const { return capacity_ - mapped_bytes_; }
    /// The bytes that can still be unmapped now (0 in fallback mode).
    uint64_t sheddable_bytes() const { return using_vmm_ ? mapped_bytes_ : 0; }
    /// Whether the slab is backed by the virtual memory range (false: plain cudaMalloc fallback).
    bool using_vmm() const { return using_vmm_; }
    /// Whether granule `idx` is currently mapped (always false in fallback mode or out of range).
    bool granule_mapped(size_t idx) const {
        return using_vmm_ && idx < handles_.size() && handles_[idx] != 0;
    }

    /// Unmaps up to `want_bytes` (rounded down to whole 128 MiB granules) from the highest mapped granules.  Syncs the
    /// device first.  Returns the bytes actually unmapped.
    uint64_t shed(uint64_t want_bytes, std::string& err);
    /// Maps up to `want_bytes` (rounded down to whole granules) back from the lowest unmapped granules.  On an allocation
    /// failure every granule mapped by this call is rolled back and 0 is returned with `err` set.
    uint64_t map(uint64_t want_bytes, std::string& err);

    /// Release every mapping and the address range (or the fallback allocation).  Idempotent.
    void release();

private:
    bool open_fallback(uint64_t bytes, std::string& err, int device);
    uint8_t* base_ = nullptr;
    uint64_t capacity_ = 0;
    uint64_t mapped_bytes_ = 0;
    int device_ = -1;
    bool using_vmm_ = false;
    // Per 128 MiB granule: the physical allocation handle, 0 when unmapped.
    std::vector<unsigned long long> handles_;
};

}  // namespace moengine::core
