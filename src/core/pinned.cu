// src/core/pinned.cu - the pinned host arena.
#include "moengine/core/pinned.hpp"
#include "moengine/core/ram_load.hpp"
#include "moengine/platform/file.hpp"
#include "moengine/platform/memory.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>
#include "moengine/log.hpp"

namespace moengine::core {

uint64_t fnv1a64(const uint8_t* p, uint64_t n, uint64_t seed) {
    uint64_t h = seed;
    for (uint64_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

namespace {
std::vector<uint64_t> uniform_bounds(uint64_t bytes, uint64_t slice) {
    std::vector<uint64_t> b;
    if (bytes == 0 || slice == 0) return b;
    uint64_t off = 0;
    while (off < bytes) {
        b.push_back(off);
        if (bytes - off <= slice) break;
        off += slice;
    }
    b.push_back(bytes);
    return b;
}
}  // namespace

PinnedArena::PinnedArena(uint64_t bytes, uint64_t slice) : PinnedArena(bytes, uniform_bounds(bytes, slice)) {
    if (slice_bytes) slice_bytes = slice;   // sliced registration: record the uniform size
}

PinnedArena::PinnedArena(uint64_t bytes, const std::vector<uint64_t>& bounds,
                         const std::string& shared_file, uint64_t shared_hash,
                         bool per_slice_sheddable) : capacity(bytes) {
    if (bytes == 0) return;
    const bool use_per_slice = per_slice_sheddable && bounds.size() >= 2 && shared_file.empty();
    moengine::platform::RegionBacking region_backing = moengine::platform::RegionBacking::NormalPages;
    base = moengine::platform::alloc_region(bytes, region_backing, note, shared_file, shared_hash, mapping_base,
                                          mapping_bytes, /*allow_large_pages=*/!use_per_slice);
    backing = region_backing == moengine::platform::RegionBacking::LargePages ? PageBacking::LargePages
                                                                             : PageBacking::NormalPages;

    // Register with CUDA BEFORE any page is touched: cudaHostRegister pins what is resident now, and a region
    // that has already been faulted in page by page is far more expensive to register and may fail outright.
    if (base && use_per_slice) {
        sheddable = true;
        slice_bytes = 1;
        slice_bounds = bounds;
        const size_t n_slices = slice_bounds.size() - 1;
        slice_pinned.assign(n_slices, 0);
        slice_starts.reserve(n_slices);
        const uint64_t page = moengine::platform::system_page_size();
        const bool base_aligned = page > 0 && (reinterpret_cast<uintptr_t>(base) % page == 0);
        std::string first_err;
        for (size_t i = 0; i < n_slices; ++i) {
            const uint64_t off = slice_bounds[i];
            const uint64_t end = slice_bounds[i + 1];
            if (end <= off || end > bytes) continue;
            if (!base_aligned || (off % page) != 0 || (end % page) != 0) {
                if (first_err.empty()) first_err = "slice not OS-page-aligned";
                continue;
            }
            const cudaError_t e = cudaHostRegister((uint8_t*) base + off, (size_t) (end - off),
                                                   cudaHostRegisterPortable);
            if (e == cudaSuccess) {
                slice_pinned[i] = 1;
                slice_starts.push_back(off);
                registered_bytes += (end - off);
                ++registered_slices;
            } else {
                if (first_err.empty()) first_err = cudaGetErrorString(e);
                (void) cudaGetLastError();
            }
        }
        if (registered_slices == (int) n_slices) {
            note = "cudaHostRegister PORTABLE per-slice ok (" + std::to_string(registered_slices) + " slices); " + note;
        } else {
            note = "cudaHostRegister per-slice partial (" + std::to_string(registered_slices) + "/" +
                   std::to_string(n_slices) + " slices pinned, " + std::to_string(registered_bytes >> 30) +
                   " GiB; first err: " + first_err + "); " + note;
        }
    } else if (base) {
        const RamPin p = pin_ram(base, bytes, bytes, bounds, /*mapped=*/true);
        registered_bytes = p.registered_bytes;
        locked_bytes = p.locked_bytes;
        if (p.refused.empty()) {
            note = "cudaHostRegister PORTABLE ok; " + note;
        } else if (p.sliced) {
            slice_bytes = 1;   // sliced; the uniform constructor records the size
            slice_starts = p.slice_starts;
            registered_slices = p.slices;
            char gib[32];
            std::snprintf(gib, sizeof gib, "%.1f", (double) p.cap / (double) (1ull << 30));
            note = "cudaHostRegister of the whole arena FAILED (" + p.refused + "); " +
                   (p.capped ? "slices capped at " + std::string(gib) + " GiB (" + p.cap_why + "); " : std::string()) +
                   std::to_string(registered_slices) + " slices pinned (" + std::to_string(registered_bytes >> 30) +
                   " GiB); " + note;
            if (registered_bytes < bytes) note = p.lock_note + "; " + note;
        } else {
            note = "cudaHostRegister FAILED (" + p.refused + ") - the arena is NOT pinned, so copies will be slow; " + note;
            note = p.lock_note + "; " + note;
        }
    }
}

bool PinnedArena::unregister_slice(size_t i) {
    if (!base || !sheddable || i >= slice_pinned.size()) return false;
    if (!slice_pinned[i]) return true;
    const uint64_t off = slice_bounds[i];
    const uint64_t len = slice_bounds[i + 1] - off;
    const cudaError_t e = cudaHostUnregister((uint8_t*) base + off);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    slice_pinned[i] = 0;
    if (registered_bytes >= len) registered_bytes -= len;
    else registered_bytes = 0;
    if (registered_slices > 0) --registered_slices;
    return true;
}

bool PinnedArena::register_slice(size_t i) {
    if (!base || !sheddable || i >= slice_pinned.size()) return false;
    if (slice_pinned[i]) return true;
    const uint64_t off = slice_bounds[i];
    const uint64_t len = slice_bounds[i + 1] - off;
    if (len == 0 || off + len > capacity) return false;
    const cudaError_t e = cudaHostRegister((uint8_t*) base + off, (size_t) len, cudaHostRegisterPortable);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    slice_pinned[i] = 1;
    registered_bytes += len;
    ++registered_slices;
    return true;
}

PinnedArena::~PinnedArena() {
    if (base) {
        if (locked_bytes) moengine::platform::unlock_resident((uint8_t*) base + (slice_bytes ? registered_bytes : 0), locked_bytes);
        if (sheddable) {
            for (size_t i = 0; i < slice_pinned.size(); ++i) {
                if (slice_pinned[i]) {
                    if (cudaHostUnregister((uint8_t*) base + slice_bounds[i]) != cudaSuccess) (void) cudaGetLastError();
                }
            }
        } else if (slice_bytes) {
            for (uint64_t off : slice_starts) {
                if (cudaHostUnregister((uint8_t*) base + off) != cudaSuccess) (void) cudaGetLastError();
            }
        } else if (registered_bytes > 0) {
            if (cudaHostUnregister(base) != cudaSuccess) (void) cudaGetLastError();
        }
        moengine::platform::free_region(mapping_base ? mapping_base : base, mapping_bytes ? mapping_bytes : capacity);
        base = nullptr;
        mapping_base = nullptr;
        mapping_bytes = 0;
    }
}

StreamStats stream_bandwidth(const uint8_t* src, uint64_t bytes, uint64_t chunk, int iters) {
    StreamStats st;
    st.bytes = bytes * (uint64_t) iters;
    st.chunk = chunk;
    uint8_t* dst = nullptr;
    cudaStream_t s{};
    if (cudaMalloc(&dst, (size_t) chunk) != cudaSuccess) {
        (void) cudaGetLastError();
        moengine::log::error("moengine", "stream_bandwidth: cudaMalloc failed for %llu B", (unsigned long long) chunk);
        st.seconds = -1.0;
        return st;
    }
    bool ok = cudaStreamCreate(&s) == cudaSuccess;

    // one untimed pass so the first transfer's page-fault and setup cost is not in the measurement
    for (uint64_t off = 0; ok && off + chunk <= bytes; off += chunk) {
        ok = cudaMemcpyAsync(dst, src + off, (size_t) chunk, cudaMemcpyHostToDevice, s) == cudaSuccess;
    }
    ok = ok && cudaStreamSynchronize(s) == cudaSuccess;

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; ok && it < iters; ++it) {
        for (uint64_t off = 0; ok && off + chunk <= bytes; off += chunk) {
            ok = cudaMemcpyAsync(dst, src + off, (size_t) chunk, cudaMemcpyHostToDevice, s) == cudaSuccess;
        }
    }
    ok = ok && cudaStreamSynchronize(s) == cudaSuccess;
    st.seconds = ok ? std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() : -1.0;
    if (!ok) (void) cudaGetLastError();

    if (s) (void) cudaStreamDestroy(s);
    (void) cudaFree(dst);
    return st;
}

}  // namespace moengine::core
