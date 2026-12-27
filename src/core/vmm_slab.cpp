// src/core/vmm_slab.cpp - see moengine/core/vmm_slab.hpp.
#include "moengine/core/vmm_slab.hpp"

#include "moengine/core/on_device.hpp"
#include "moengine/core/residency_ladder.hpp"
#include "moengine/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>

namespace moengine::core {

namespace {
constexpr uint64_t kGranule = kShedGranuleBytes;

std::string cuda_error(const char* what, cudaError_t e) {
    return std::string("vmm slab: ") + what + ": " + cudaGetErrorString(e);
}
}  // namespace

VmmSlab::~VmmSlab() { release(); }

bool VmmSlab::open_fallback(uint64_t bytes, std::string& err, int device) {
    const OnDevice on(device);
    void* p = nullptr;
    if (cudaMalloc(&p, (size_t) bytes) != cudaSuccess) {
        const cudaError_t e = cudaGetLastError();
        err = cuda_error("out of device memory", e);
        return false;
    }
    base_ = static_cast<uint8_t*>(p);
    capacity_ = mapped_bytes_ = bytes;
    device_ = device;
    using_vmm_ = false;
    handles_.clear();
    return true;
}

bool VmmSlab::open(uint64_t bytes, std::string& err, int device) {
    release();
    if (bytes == 0) {
        err = "vmm slab: size is zero";
        return false;
    }
    if (device < 0) device = 0;
    if (bytes > std::numeric_limits<uint64_t>::max() - (kGranule - 1)) {
        err = "vmm slab: size overflows the 128 MiB granule rounding";
        return false;
    }
    const uint64_t capacity = ResidencyLadder::granule_up(bytes);
    if (capacity == 0 || capacity % kGranule != 0) {
        err = "vmm slab: invalid capacity";
        return false;
    }
    const OnDevice on(device);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess &&
        bytes > static_cast<uint64_t>(prop.totalGlobalMem)) {
        err = "vmm slab: requested bytes exceed the device's total memory";
        return false;
    }
    (void) cudaGetLastError();
    const uint64_t gran = vmm::supported() ? vmm::granularity() : 0;
    if (gran > 0 && kGranule % gran == 0) {
        if (uint8_t* va = vmm::reserve(capacity); va != nullptr) {
            const size_t n = (size_t) (capacity / kGranule);
            std::vector<unsigned long long> handles(n, 0);
            uint64_t off = 0;
            bool ok = true;
            bool oom = false;
            for (size_t i = 0; i < n; ++i, off += kGranule) {
                bool this_oom = false;
                const unsigned long long h = vmm::map(va + off, kGranule, &this_oom);
                if (h == 0) {
                    ok = false;
                    oom = oom || this_oom;
                    break;
                }
                handles[i] = h;
            }
            if (ok) {
                base_ = va;
                capacity_ = capacity;
                mapped_bytes_ = capacity;
                device_ = device;
                using_vmm_ = true;
                handles_ = std::move(handles);
                return true;
            }
            (void) cudaDeviceSynchronize();
            for (size_t i = 0; i < n; ++i)
                if (handles[i] != 0) vmm::unmap(va + (uint64_t) i * kGranule, kGranule, handles[i]);
            vmm::release_range(va, capacity);
            err = oom ? "vmm slab: out of device memory mapping the granules"
                      : "vmm slab: the reserved range could not be mapped";
        } else {
            err = "vmm slab: the address range could not be reserved";
        }
    } else {
        err = "vmm slab: virtual memory management is unavailable or the granularity does not divide 128 MiB";
    }
    // Fall back to one plain allocation; the slab is then never sheddable.
    std::string fallback_err;
    if (open_fallback(bytes, fallback_err, device)) {
        err.clear();
        return true;
    }
    err += "; " + fallback_err;
    return false;
}

uint64_t VmmSlab::shed(uint64_t want_bytes, std::string& err) {
    if (base_ == nullptr) {
        err = "vmm slab: the slab is not open";
        return 0;
    }
    if (!using_vmm_) {
        err = "vmm slab: this slab is not backed by virtual memory management";
        return 0;
    }
    const uint64_t want_granules = want_bytes / kGranule;
    const uint64_t have_granules = mapped_bytes_ / kGranule;
    if (want_granules == 0 || have_granules == 0) return 0;
    const uint64_t target = std::min(want_granules, have_granules);
    const OnDevice on(device_);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        const cudaError_t e = cudaGetLastError();
        err = cuda_error("cannot synchronize before unmapping", e);
        return 0;
    }
    uint64_t moved = 0;
    for (uint64_t n = 0; n < target; ++n) {
        // Mapped granules are always the prefix [0, mapped_bytes_/kGranule): unmap the highest mapped one.
        const size_t i = (size_t) (mapped_bytes_ / kGranule) - 1;
        const unsigned long long h = handles_[i];
        if (h == 0) {
            err = "vmm slab: mapped granule has no allocation handle";
            break;
        }
        if (!vmm::unmap(base_ + (uint64_t) i * kGranule, kGranule, h)) {
            err = "vmm slab: a mapped granule could not be unmapped";
            break;
        }
        handles_[i] = 0;
        mapped_bytes_ -= kGranule;
        moved += kGranule;
    }
    return moved;
}

uint64_t VmmSlab::map(uint64_t want_bytes, std::string& err) {
    if (base_ == nullptr) {
        err = "vmm slab: the slab is not open";
        return 0;
    }
    if (!using_vmm_) {
        err = "vmm slab: this slab is not backed by virtual memory management";
        return 0;
    }
    const uint64_t want_granules = want_bytes / kGranule;
    const uint64_t start = mapped_bytes_ / kGranule;
    const uint64_t total = capacity_ / kGranule;
    if (want_granules == 0 || start >= total) return 0;
    const uint64_t count = std::min(want_granules, total - start);
    const OnDevice on(device_);
    uint64_t done = 0;
    for (uint64_t n = 0; n < count; ++n) {
        const size_t i = (size_t) (start + n);
        bool oom = false;
        const unsigned long long h = vmm::map(base_ + (uint64_t) i * kGranule, kGranule, &oom);
        if (h == 0) {
            err = oom ? "vmm slab: out of device memory mapping the slab back"
                      : "vmm slab: the slab's backing could not be mapped";
            // Roll back every granule this call mapped, highest first, so the mapped granules stay one contiguous prefix.
            for (uint64_t j = done; j > 0; --j) {
                const size_t r = (size_t) (start + j - 1);
                if (vmm::unmap(base_ + (uint64_t) r * kGranule, kGranule, handles_[r])) {
                    handles_[r] = 0;
                    mapped_bytes_ -= kGranule;
                } else {
                    err += "; rollback unmap failed";
                    break;
                }
            }
            return 0;
        }
        handles_[i] = h;
        mapped_bytes_ += kGranule;
        ++done;
    }
    return done * kGranule;
}

void VmmSlab::release() {
    if (base_ == nullptr) return;
    const OnDevice on(device_);
    if (!using_vmm_) {
        (void) cudaFree(base_);
    } else {
        (void) cudaDeviceSynchronize();
        const uint64_t mapped = mapped_bytes_ / kGranule;
        for (uint64_t i = 0; i < mapped; ++i) {
            if (handles_[(size_t) i] != 0) {
                vmm::unmap(base_ + i * kGranule, kGranule, handles_[(size_t) i]);
                handles_[(size_t) i] = 0;
            }
        }
        vmm::release_range(base_, capacity_);
    }
    base_ = nullptr;
    capacity_ = 0;
    mapped_bytes_ = 0;
    device_ = -1;
    using_vmm_ = false;
    handles_.clear();
}

}  // namespace moengine::core
