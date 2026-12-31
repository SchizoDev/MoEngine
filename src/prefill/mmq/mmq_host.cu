// The host side of the MMQ kernels: error reporting, the properties of each device and the cache of scratch buffers
// that the stream-k fixup of a launch takes from, and the explicit load of a kernel.
#include "mmq_common.cuh"
#include "moengine/core/device.hpp"
#include "moengine/core/on_device.hpp"

#include <cuda.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>
#include "moengine/log.hpp"

[[noreturn]] void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    moengine::log::error("moengine", "mmq: %s: %s\n  in %s at %s:%d", msg, stmt, func, file, line);
    throw std::runtime_error(std::string("mmq cuda error: ") + (msg ? msg : "unknown"));
}

int ggml_cuda_get_device() {
    int id = 0;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

void ggml_cuda_func_load(const void * symbol) {
    using Load = CUresult (CUDAAPI *)(CUfunction);
    static const Load load = [] {
        void * p = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuFuncLoad", &p, 12040, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            (void) cudaGetLastError();
            p = nullptr;
        }
        return (Load) p;
    }();
    cudaFunction_t f = nullptr;
    CUDA_CHECK(cudaGetFuncBySymbol(&f, symbol));
    if (load == nullptr || load((CUfunction) f) != CUDA_SUCCESS)
        GGML_ABORT("cannot load a kernel (cuFuncLoad)");
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = [] {
        ggml_cuda_device_info in = {};
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) n = 0;
        n = n > GGML_CUDA_MAX_DEVICES ? GGML_CUDA_MAX_DEVICES : n;
        in.device_count = n;
        for (int id = 0; id < n; ++id) {
            // cudaDeviceGetAttribute is ABI-stable across runtime versions, a cudaDeviceProp is not.
            int smpbo = 0, ws = 0;
            if (cudaDeviceGetAttribute(&smpbo, cudaDevAttrMaxSharedMemoryPerBlockOptin, id) != cudaSuccess ||
                cudaDeviceGetAttribute(&ws, cudaDevAttrWarpSize, id) != cudaSuccess) {
                (void) cudaGetLastError();
                continue;
            }
            auto & d = in.devices[id];
            d.smpbo = (size_t) smpbo;
            d.nsm = moengine::core::plan_sms(id);   // the stream-k split: the planning card's, so a stage computes its bits
            d.warp_size = ws;
        }
        return in;
    }();
    return info;
}

namespace {
// Buffers are kept and reused: MMQ asks for the same few sizes every launch (its stream-k fixup tiles).
struct CachingPool : ggml_cuda_pool {
    int device;
    explicit CachingPool(int dev) : device(dev) {}
    struct Buf { void * p; size_t size; bool used; cudaEvent_t ready; bool pending; };
    std::vector<Buf> bufs;
    std::mutex mu;
    void * alloc(size_t size, size_t * actual_size) override {
        std::lock_guard<std::mutex> lk(mu);
        const moengine::core::OnDevice od(device);
        for (auto & b : bufs) {
            if (b.used || b.size < size) continue;
            if (b.pending) {
                if (b.ready == nullptr) continue;
                const cudaError_t q = cudaEventQuery(b.ready);
                if (q != cudaSuccess) {
                    if (q != cudaErrorNotReady) (void) cudaGetLastError();
                    continue;
                }
                b.pending = false;
            }
            b.used = true;
            *actual_size = b.size;
            return b.p;
        }
        void * p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, size));
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            ev = nullptr;
        }
        bufs.push_back({p, size, true, ev, false});
        *actual_size = size;
        return p;
    }
    void free(void * ptr, size_t size) override {
        free_on(ptr, size, nullptr);
    }
    void free_on(void * ptr, size_t, cudaStream_t stream) override {
        std::lock_guard<std::mutex> lk(mu);
        const moengine::core::OnDevice od(device);
        for (auto & b : bufs) {
            if (b.p == ptr) {
                if (b.ready != nullptr) {
                    const cudaError_t r = cudaEventRecord(b.ready, stream);
                    if (r == cudaSuccess) {
                        b.pending = true;
                        b.used = false;
                    } else {
                        (void) cudaGetLastError();
                        // Fail closed: keep buffer un-reusable until teardown.
                        b.pending = true;
                    }
                } else {
                    // Fail closed: without an event we cannot prove the buffer is idle.
                    b.pending = true;
                }
                return;
            }
        }
    }
    ~CachingPool() override {
        const moengine::core::OnDevice od(device);
        for (auto & b : bufs) {
            if (b.pending && b.ready != nullptr) (void) cudaEventSynchronize(b.ready);
            if (b.ready != nullptr) cudaEventDestroy(b.ready);
            cudaFree(b.p);
        }
    }
};
}  // namespace

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int device) {
    return std::unique_ptr<ggml_cuda_pool>(new CachingPool(device));
}

ggml_backend_cuda_context::~ggml_backend_cuda_context() {}
