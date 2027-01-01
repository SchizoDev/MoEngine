// src/models/inkling2/kernels/doorbell.cu - graph-capturable hybrid CPU/GPU expert hand-off for Inkling 2.
//
// One visit's router ids and MLP input rows are published to pinned host memory and a doorbell word raised on the
// visit's stream.  A host coordinator thread computes the spilled experts into a mapped output buffer and publishes a
// completion ticket; a GPU kernel waits for that ticket, copies the CPU rows over the missed pairs, and the normal
// combine kernel runs.  No host synchronization occurs inside the forward, so decode windows (including speculative
// verify windows) can be captured and replayed as CUDA graphs.
#include "moengine/models/inkling2/kernels.hpp"

#include "moengine/kernels/doorbell.cuh"

#include <cuda_runtime.h>

namespace moengine::models::inkling2::kernels {
namespace {

using moengine::kernels::doorbell_load_acquire;
using moengine::kernels::doorbell_load_relaxed;
using moengine::kernels::doorbell_spin;
using moengine::kernels::doorbell_store_relaxed;
using moengine::kernels::doorbell_store_release;

__global__ void __launch_bounds__(256) cpu_ring_kernel(
    const int32_t* __restrict__ ids, const float* __restrict__ x,
    int rows, int layer, int k, int H, const unsigned long long* __restrict__ blobs,
    float* __restrict__ x_m, int32_t* __restrict__ ids_m, uint8_t* __restrict__ miss_m,
    CpuBell* bell, uint32_t* seq) {
    const int n_pairs = rows * k;
    for (int i = threadIdx.x; i < rows * H; i += blockDim.x) x_m[i] = x[i];
    __shared__ uint32_t ticket;
    if (threadIdx.x == 0) {
        ticket = *seq + 1u;
        if (!ticket) ticket = 1u;
        *seq = ticket;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < n_pairs; p += blockDim.x) {
        const int e = ids[p];
        ids_m[p] = e;
        miss_m[p] = (e >= 0 && blobs[static_cast<size_t>(e)] == 0ull) ? 1u : 0u;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        doorbell_store_relaxed(&bell->ticket, ticket);
        __threadfence_system();
        doorbell_store_release(&bell->ring, 1u | (static_cast<uint32_t>(layer) << 8) | (static_cast<uint32_t>(rows) << 16));
    }
}

__global__ void __launch_bounds__(32) cpu_wait_kernel(CpuBell* bell) {
    if (threadIdx.x != 0) return;
    const uint32_t ticket = doorbell_load_acquire(&bell->ticket);
    if (ticket == 0) return;
    (void)doorbell_spin(&bell->done, ticket, &bell->abort, 8);
}

__global__ void __launch_bounds__(256) cpu_merge_kernel(
    const uint8_t* __restrict__ miss_m, const float* __restrict__ cpu,
    float* __restrict__ out, int pairs, int H) {
    const int p = blockIdx.x;
    if (p >= pairs) return;
    if (!miss_m[p]) return;
    for (int c = threadIdx.x; c < H; c += blockDim.x)
        out[static_cast<size_t>(p) * H + c] = cpu[static_cast<size_t>(p) * H + c];
}

}  // namespace

void cpu_ring(const int32_t* ids, const float* x, int rows, int layer, int k, int H,
              const unsigned long long* blobs, float* x_m, int32_t* ids_m, uint8_t* miss_m,
              CpuBell* bell, uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    cpu_ring_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        ids, x, rows, layer, k, H, blobs, x_m, ids_m, miss_m, bell, seq);
}

void cpu_wait(CpuBell* bell, void* stream) {
    cpu_wait_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(bell);
}

void cpu_merge(const uint8_t* miss_m, const float* cpu, float* out, int pairs, int H, void* stream) {
    if (pairs <= 0) return;
    cpu_merge_kernel<<<static_cast<unsigned>(pairs), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        miss_m, cpu, out, pairs, H);
}

}  // namespace moengine::models::inkling2::kernels
