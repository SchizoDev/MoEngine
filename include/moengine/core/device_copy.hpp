// include/moengine/core/device_copy.hpp - a synchronous copy to the device that has landed when it returns.
//
// Header-only, so the vision libraries and the test programs that do not link `core` use it too.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>

namespace moengine::core {

/// Whether any CUDA device of this process is an integrated GPU (cudaDevAttrIntegrated), asked once.
inline bool any_integrated_device() {
    static const bool any = [] {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        for (int d = 0; d < n; ++d) {
            int integrated = 0;
            if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, d) == cudaSuccess && integrated != 0) return true;
            (void) cudaGetLastError();
        }
        return false;
    }();
    return any;
}

/// cudaMemcpy, whose host-to-device copy has landed when this returns.
///
/// cudaMemcpy from pageable host memory may return once the bytes are staged, before they reach the device (the runtime's
/// documentation says so). When a subsequent kernel runs on a cudaStreamNonBlocking stream (which does not synchronize
/// with the default stream), both integrated GPUs and discrete GPUs (observed on Blackwell sm_120 during RAM conversation
/// cache restores) can read stale/half-written device memory. Synchronizing the default stream after every copy towards
/// the device guarantees the staged bytes have landed in VRAM before returning, without waiting on non-blocking streams.
inline cudaError_t device_copy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    const cudaError_t e = cudaMemcpy(dst, src, count, kind);
    if (e != cudaSuccess || kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice)
        return e;
    return cudaStreamSynchronize(nullptr);   // the default stream: the staged bytes have reached the device
}

/// cudaMemcpy2D with the same H2D completion guarantee as device_copy() for subsequent non-blocking streams (#294).
inline cudaError_t device_copy_2d(void* dst, size_t dpitch, const void* src, size_t spitch,
                                  size_t width, size_t height, cudaMemcpyKind kind) {
    const cudaError_t e = cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
    if (e != cudaSuccess || kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice)
        return e;
    return cudaStreamSynchronize(nullptr);   // the default stream: the staged bytes have reached the device
}

}  // namespace moengine::core
