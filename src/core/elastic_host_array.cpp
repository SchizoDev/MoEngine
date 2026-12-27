// src/core/elastic_host_array.cpp - see elastic_host_array.hpp.
#include "moengine/core/elastic_host_array.hpp"

#include "moengine/core/on_device.hpp"
#include "moengine/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <limits>

namespace moengine::core {

ElasticHostArray::~ElasticHostArray() {
    if (!base_) return;
    const OnDevice on_device(device_);
    if (!chunks_.empty()) {
        // Ensure no GPU kernel is still reading mapped host KV before unregistering.
        if (cudaDeviceSynchronize() == cudaSuccess) {
            for (const Chunk& c : chunks_) {
                (void) cudaHostUnregister(base_ + c.off);
                (void) moengine::platform::decommit_virtual_range(base_, c.off, c.bytes);
            }
        } else {
            (void) cudaGetLastError();
            return;
        }
    }
    moengine::platform::release_virtual_range(base_, reserved_);
    base_ = nullptr;
}

bool ElasticHostArray::open(uint64_t bytes, std::string& err, uint64_t chunk_bytes) {
    if (bytes == 0) bytes = 1;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    int can_map = 0;
    if (dev >= 0 && (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev) != cudaSuccess || !can_map)) {
        (void) cudaGetLastError();
        err = "device does not support mapped host memory for KV offload";
        return false;
    }
    const uint64_t page = std::max<uint64_t>(4096, moengine::platform::system_page_size());
    const uint64_t raw_chunk = chunk_bytes > 0 ? chunk_bytes : (16ull << 20);
    const uint64_t aligned_chunk = (raw_chunk + page - 1) / page * page;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    if (bytes > kMax - (aligned_chunk - 1)) {
        err = "requested host KV reservation overflows address size";
        return false;
    }
    const uint64_t res = (bytes + aligned_chunk - 1) / aligned_chunk * aligned_chunk;
    void* va = moengine::platform::reserve_virtual_range(res);
    if (!va) {
        err = "failed to reserve host virtual address space for offloaded KV (" +
              std::to_string((unsigned long long) (res >> 20)) + " MiB)";
        return false;
    }
    device_ = dev;
    base_ = static_cast<uint8_t*>(va);
    reserved_ = res;
    chunk_ = aligned_chunk;
    backed_ = 0;
    unusable_ = false;
    out_of_memory_ = false;
    chunks_.clear();
    return true;
}

uint64_t ElasticHostArray::growth(uint64_t bytes) const {
    if (!base_ || chunk_ == 0 || bytes <= backed_ || bytes > reserved_) return 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t rounded = bytes <= kMax - (chunk_ - 1) ? (bytes + chunk_ - 1) / chunk_ * chunk_ : reserved_;
    const uint64_t target = std::min(reserved_, rounded);
    return target > backed_ ? target - backed_ : 0;
}

bool ElasticHostArray::ensure(uint64_t bytes, uint64_t keep_free_ram, std::string& err) {
    out_of_memory_ = false;
    if (unusable_) {
        err = "the host KV array's backing is uncertain";
        return false;
    }
    if (bytes <= backed_) return true;
    if (bytes > reserved_) {
        err = "the host KV array is full";
        return false;
    }
    const uint64_t need = growth(bytes);
    if (need == 0) return true;
    if (keep_free_ram > 0) {
        const uint64_t avail = moengine::platform::available_memory();
        if (avail > 0 && (keep_free_ram > avail || need > avail - keep_free_ram)) {
            out_of_memory_ = true;
            err = "out of host RAM for offloaded KV (" + std::to_string((unsigned long long) (avail >> 20)) +
                  " MiB available, " + std::to_string((unsigned long long) (need >> 20)) + " MiB needed, " +
                  std::to_string((unsigned long long) (keep_free_ram >> 20)) + " MiB reserve)";
            return false;
        }
    }
    const OnDevice on_device(device_);
    const uint64_t prev_backed = backed_;
    const size_t prev_chunks = chunks_.size();
    uint64_t off = backed_;
    const uint64_t target = backed_ + need;
    while (off < target) {
        const uint64_t len = std::min<uint64_t>(chunk_, target - off);
        uint8_t* ptr = base_ + off;
        if (!moengine::platform::commit_virtual_range(base_, off, len)) {
            out_of_memory_ = true;
            err = "failed to commit host RAM chunk for offloaded KV";
            break;
        }
        std::memset(ptr, 0, (size_t) len);
        const cudaError_t reg = cudaHostRegister(ptr, (size_t) len, cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (reg != cudaSuccess) {
            (void) cudaGetLastError();
            (void) moengine::platform::decommit_virtual_range(base_, off, len);
            out_of_memory_ = (reg == cudaErrorMemoryAllocation);
            err = std::string("cudaHostRegister failed for offloaded KV chunk: ") + cudaGetErrorString(reg);
            break;
        }
        void* dptr = nullptr;
        const cudaError_t gdp = cudaHostGetDevicePointer(&dptr, ptr, 0);
        if (gdp != cudaSuccess || dptr != ptr) {
            (void) cudaGetLastError();
            (void) cudaHostUnregister(ptr);
            (void) moengine::platform::decommit_virtual_range(base_, off, len);
            err = "mapped host KV requires unified virtual addressing (device pointer != host pointer)";
            break;
        }
        chunks_.push_back({off, len});
        off += len;
    }
    if (off < target) {
        // Transactional rollback of newly pinned chunks in this call.
        while (chunks_.size() > prev_chunks) {
            const Chunk c = chunks_.back();
            chunks_.pop_back();
            (void) cudaHostUnregister(base_ + c.off);
            (void) moengine::platform::decommit_virtual_range(base_, c.off, c.bytes);
        }
        backed_ = prev_backed;
        return false;
    }
    backed_ = target;
    return true;
}

void ElasticHostArray::trim(uint64_t bytes) {
    if (unusable_ || !base_ || chunks_.empty() || chunks_.back().off < bytes) return;
    const OnDevice on_device(device_);
    // Wait for any active GPU kernels reading this host KV before unmapping (sync-ok: trim runs between requests/slots).
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        unusable_ = true;
        return;
    }
    while (!chunks_.empty() && chunks_.back().off >= bytes) {
        const Chunk c = chunks_.back();
        const cudaError_t unreg = cudaHostUnregister(base_ + c.off);
        if (unreg != cudaSuccess) {
            (void) cudaGetLastError();
            unusable_ = true;
            break;
        }
        (void) moengine::platform::decommit_virtual_range(base_, c.off, c.bytes);
        chunks_.pop_back();
    }
    backed_ = chunks_.empty() ? 0 : (chunks_.back().off + chunks_.back().bytes);
}

}  // namespace moengine::core
