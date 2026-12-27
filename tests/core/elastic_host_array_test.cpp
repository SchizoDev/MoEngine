// tests/core/elastic_host_array_test.cpp - demand-backed pinned UVA host KV array test (PR #190/#184).
#include "moengine/core/elastic_host_array.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <string>

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::fprintf(stderr, "SKIP: no CUDA device available\n");
        return 77;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        std::fprintf(stderr, "SKIP: cudaSetDevice(0) failed\n");
        return 77;
    }
    int can_map = 0;
    if (cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0) != cudaSuccess || !can_map) {
        std::fprintf(stderr, "SKIP: device does not support mapped host memory\n");
        return 77;
    }

    moengine::core::ElasticHostArray arr;
    std::string err;
    constexpr uint64_t kChunk = 4ull << 20;
    constexpr uint64_t kReserve = 64ull << 20;
    CHECK(arr.open(kReserve, err, kChunk), ("open failed: " + err).c_str());
    CHECK(arr.data() != nullptr, "base pointer null");
    CHECK(arr.backed() == 0, "initial backed bytes must be 0");
    CHECK(arr.capacity() >= kReserve, "capacity too small");
    CHECK(arr.growth(1) == kChunk, "first growth should equal 1 chunk");

    // Demand-back 2 chunks and verify UVA pointer identity + host/device readability.
    CHECK(arr.ensure(kChunk + 4096, 0, err), ("ensure 2 chunks failed: " + err).c_str());
    CHECK(arr.backed() == 2 * kChunk, "expected 2 chunks backed");
    void* dptr = nullptr;
    CHECK(cudaHostGetDevicePointer(&dptr, arr.data(), 0) == cudaSuccess, "cudaHostGetDevicePointer failed");
    CHECK(dptr == arr.data(), "UVA pointer mismatch");

    // Write pattern on host, copy to device buffer, copy back, verify bit-exactness.
    uint8_t* p = arr.data();
    for (size_t i = 0; i < 4096; ++i) p[i] = static_cast<uint8_t>((i * 37 + 11) & 0xff);
    for (size_t i = 0; i < 4096; ++i) p[kChunk + i] = static_cast<uint8_t>((i * 53 + 7) & 0xff);

    uint8_t* dev = nullptr;
    CHECK(cudaMalloc(&dev, 4096) == cudaSuccess, "cudaMalloc failed");
    uint8_t host_out[4096] = {};
    CHECK(cudaMemcpy(dev, p + kChunk, 4096, cudaMemcpyHostToDevice) == cudaSuccess, "H2D from chunk 1 failed");
    CHECK(cudaMemcpy(host_out, dev, 4096, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H verify failed");
    CHECK(std::memcmp(host_out, p + kChunk, 4096) == 0, "chunk 1 data mismatch");
    cudaFree(dev);

    // Trim back to 1 chunk, verify base address unchanged and chunk 0 still intact.
    uint8_t* const orig_base = arr.data();
    arr.trim(kChunk);
    CHECK(arr.data() == orig_base, "base address moved across trim");
    CHECK(arr.backed() == kChunk, "trim to 1 chunk failed");
    for (size_t i = 0; i < 4096; ++i) {
        CHECK(arr.data()[i] == static_cast<uint8_t>((i * 37 + 11) & 0xff), "chunk 0 corrupted after trim");
    }

    // Trim to 0 and re-ensure cleanly.
    arr.trim(0);
    CHECK(arr.backed() == 0, "trim to 0 failed");
    CHECK(arr.ensure(kChunk, 0, err), ("re-ensure failed: " + err).c_str());
    CHECK(arr.backed() == kChunk, "re-ensure backed mismatch");
    CHECK(arr.data()[0] == 0, "re-ensured chunk must be zero-initialized");

    std::printf("elastic_host_array_test: PASSED\n");
    return 0;
}
