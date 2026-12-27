// include/moengine/core/elastic_host_array.hpp - a contiguous host virtual address range backed on demand with
// page-locked, device-mapped (UVA) host RAM chunks. Zero physical RAM is consumed until ensured; trimming unpins
// and returns physical pages synchronously to the OS without moving the base address (captured graphs stay valid).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::core {

class ElasticHostArray {
public:
    ElasticHostArray() = default;
    ~ElasticHostArray();
    ElasticHostArray(const ElasticHostArray&) = delete;
    ElasticHostArray& operator=(const ElasticHostArray&) = delete;

    /// Reserves `bytes` of host virtual address space (rounded up to `chunk_bytes`, default 16 MiB).
    /// Consumes zero physical host RAM until `ensure()` is called.
    bool open(uint64_t bytes, std::string& err, uint64_t chunk_bytes = 16ull << 20);

    /// Commits and CUDA-pins (Portable | Mapped) chunks up to `bytes`, checking `platform::available_memory()`
    /// against `keep_free_ram`. Zeroes newly committed chunks on host before returning.
    bool ensure(uint64_t bytes, uint64_t keep_free_ram, std::string& err);

    /// Host RAM bytes `ensure(bytes)` would newly commit beyond `backed()` (chunk rounding included).
    uint64_t growth(uint64_t bytes) const;

    /// Synchronizes the CUDA device and unpins/decommits every whole chunk at offset >= `bytes`, returning
    /// physical pages immediately to Linux MemAvailable while preserving the virtual address range.
    void trim(uint64_t bytes);

    uint8_t* data() const { return base_; }
    uint64_t backed() const { return backed_; }
    uint64_t capacity() const { return reserved_; }
    uint64_t chunk_bytes() const { return chunk_; }
    bool usable() const { return !unusable_; }
    bool out_of_memory() const { return out_of_memory_; }

private:
    struct Chunk {
        uint64_t off = 0;
        uint64_t bytes = 0;
    };
    uint8_t* base_ = nullptr;
    uint64_t reserved_ = 0;
    uint64_t backed_ = 0;
    uint64_t chunk_ = 0;
    int device_ = -1;
    bool unusable_ = false;
    bool out_of_memory_ = false;
    std::vector<Chunk> chunks_;
};

}  // namespace moengine::core
