// src/kernels/cuda/slot_steer.cu - see include/moengine/kernels/slot_steer.hpp: one block a residual row, the project-out dot
// reduced in a fixed order, and the mirror of the server's per-slot table and of the bank's sets.
#include "moengine/kernels/slot_steer.hpp"

#include "moengine/core/device_copy.hpp"
#include "moengine/kernels/bf16_bits.hpp"
#include "moengine/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace moengine::kernels {
namespace {

using moengine::core::SlotModifier;

constexpr int kThreads = 256;
constexpr int kMaxHidden = 8192;   // a one-stream residual's width this hook covers
constexpr uint32_t kSteerMask = moengine::core::kSteerProjectOut | moengine::core::kSteerAdditive;

// The block's sum of v in a fixed order, every thread reading it back.  The barrier after the read is what lets a kernel
// reduce twice through one scratch array.
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) s += red[i];
    __syncthreads();
    return s;
}

// Stage: one row's steering (the row is this block's, `hidden` values at `x`), then the next step's norm for the rows this
// call steered (`renorm`): the model's own kernel wrote that norm from the unsteered row.
__device__ __forceinline__ void steer_row_stage(float* __restrict__ x, const SlotModifier* __restrict__ table,
                                                const SteerSetDev* __restrict__ sets, int32_t slot, int32_t layer,
                                                int32_t point, int32_t hidden, const SteerRenorm& renorm, float* red) {
    if (slot < 0) return;   // a row bucket's padding row
    const SlotModifier m = table[slot];
    if (m.steer_id < 0 || m.steer_alpha == 0.0f) return;   // the stock model: nothing read, nothing written
    const SteerSetDev s = sets[m.steer_id];
    if (layer < 0 || layer >= s.n_layers || s.hidden != hidden) return;
    if (s.n_points == 1 && point == 0) return;   // a single-hook set applies at the end of the layer
    const uint32_t mode = ((m.flags & kSteerMask) != 0 ? (m.flags & kSteerMask) : s.mode) & kSteerMask;
    if (mode == 0) return;
    // one stream: a set holding a direction per stream applies direction 0, the kernels' `n_streams == hc ? stream : 0`
    const int32_t pt = s.n_points >= 2 ? point : 0;
    const float* v = s.vectors + ((((int64_t) layer * s.n_streams) * s.n_points + pt) * hidden);
    if (mode & moengine::core::kSteerProjectOut) {
        float acc = 0.f;
        for (int32_t d = (int32_t) threadIdx.x; d < hidden; d += kThreads) acc = fmaf(x[d], v[d], acc);
        const float coeff = m.steer_alpha * block_sum(acc, red);
        for (int32_t d = (int32_t) threadIdx.x; d < hidden; d += kThreads) x[d] = fmaf(-coeff, v[d], x[d]);
    } else {
        const float a = m.steer_alpha;
        for (int32_t d = (int32_t) threadIdx.x; d < hidden; d += kThreads) x[d] = fmaf(a, v[d], x[d]);
    }
    if (renorm.next_w == nullptr) return;
    // the steered row's own norm: rms(x) * next_w, as the kernel that folded the next step's input in computes it
    float ss = 0.f;
    for (int32_t d = (int32_t) threadIdx.x; d < hidden; d += kThreads) ss = fmaf(x[d], x[d], ss);
    const float in = 1.0f / sqrtf(block_sum(ss, red) / (float) hidden + renorm.eps);
    for (int32_t d = (int32_t) threadIdx.x; d < hidden; d += kThreads) {
        const float val = x[d] * in * renorm.next_w[d];
        if (renorm.act != nullptr) static_cast<uint16_t*>(renorm.act)[d] = bf16_from_f32(val);
        if (renorm.xn != nullptr) renorm.xn[d] = val;
    }
}

__global__ void __launch_bounds__(kThreads)
steer_rows_kernel(float* __restrict__ x, int64_t stride, int32_t hidden, int32_t layer, int32_t point, int32_t slot,
                  const SlotModifier* __restrict__ table, const SteerSetDev* __restrict__ sets,
                  const int32_t* __restrict__ slot_of_row, const int32_t* __restrict__ uniform_slot,
                  const SteerRenorm renorm) {
    __shared__ float red[kThreads / 32];
    pdl_wait();
    pdl_launch_dependents();
    const int32_t t = (int32_t) blockIdx.x;
    const int32_t s = slot >= 0 ? slot : slot_of_row != nullptr ? slot_of_row[t] : uniform_slot != nullptr ? *uniform_slot : -1;
    float* const row = x + (int64_t) t * stride;
    SteerRenorm tail = renorm;
    if (tail.next_w != nullptr) {
        if (tail.act != nullptr) tail.act = static_cast<uint16_t*>(tail.act) + (int64_t) t * hidden;
        if (tail.xn != nullptr) tail.xn += (int64_t) t * hidden;
    }
    steer_row_stage(row, table, sets, s, layer, point, hidden, tail, red);
}

bool grow(void** p, size_t bytes, uint64_t& generation, const char* what, std::string& err) {
    cudaFree(*p);
    *p = nullptr;
    ++generation;   // a captured graph held the old address
    if (cudaMalloc(p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        (void) cudaGetLastError();
        *p = nullptr;
        err = std::string("slot steering: the ") + what + " allocation failed";
        return false;
    }
    return true;
}

}  // namespace

void steer_residual_rows(float* x, int rows, int64_t stride, int hidden, int32_t layer, int32_t point, int32_t slot,
                         const moengine::core::SlotModifier* table, const SteerSetDev* sets, const int32_t* slot_of_row,
                         const int32_t* uniform_slot, const SteerRenorm& renorm, void* stream) {
    if (x == nullptr || rows <= 0) return;
    if (hidden <= 0 || hidden > kMaxHidden || stride < hidden) throw std::invalid_argument("steer_residual_rows: the residual's shape");
    if (table == nullptr || sets == nullptr) throw std::runtime_error("steer_residual_rows: no modifier mirror on this device");
    if (point != 0 && point != 1) throw std::invalid_argument("steer_residual_rows: a layer has two hooks");
    if (slot < 0 && slot_of_row == nullptr && uniform_slot == nullptr) return;   // no slot to read: nothing steers
    launch_pdl(steer_rows_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, x, stride, hidden, layer, point,
               slot, table, sets, slot_of_row, uniform_slot, renorm);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("steer_residual_rows: ") + cudaGetErrorString(e));
}

void SteerMirror::destroy() {
    if (table_ == nullptr && sets_ == nullptr && plane_ == nullptr && row_slots_ == nullptr && uniform_slot_ == nullptr) return;
    int prev = 0;
    const bool known = cudaGetDevice(&prev) == cudaSuccess;
    (void) cudaSetDevice(device_);
    cudaFree(table_);
    cudaFree(sets_);
    cudaFree(plane_);
    cudaFree(row_slots_);
    cudaFree(uniform_slot_);
    if (h_uniform_slot_ != nullptr) cudaFreeHost(h_uniform_slot_);
    if (known) (void) cudaSetDevice(prev);
    (void) cudaGetLastError();
    table_ = nullptr;
    sets_ = nullptr;
    plane_ = nullptr;
    row_slots_ = nullptr;
    uniform_slot_ = nullptr;
    h_uniform_slot_ = nullptr;
    capacity_ = n_sets_ = rows_ = device_ = 0;
    floats_ = 0;   // the generation stays monotonic: a graph that held an address is dropped on any bump
}

bool SteerMirror::upload(const core::ModifierTable& slots, const core::SteeringBank& bank, int rows, std::string& err) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "slot steering: no device to mirror onto";
        return false;
    }
    if (table_ != nullptr && device_ != device) destroy();   // a mirror belongs to the device it was made on
    const int32_t n_sets = std::max<int32_t>(1, (int32_t) bank.count());
    const int32_t need = std::max<int32_t>(1, slots.capacity());
    const int32_t need_rows = std::max(1, rows);
    for (const SlotModifier& m : slots.raw()) {
        if (m.steer_id >= (int32_t) bank.count()) {
            err = "slot steering: a slot names steering set " + std::to_string(m.steer_id) + ", which the bank does not hold";
            return false;
        }
    }
    uint64_t floats = 0;
    for (int32_t id = 0; id < (int32_t) bank.count(); ++id) {
        const core::SteeringVectorSet* set = bank.get(id);
        if (set == nullptr) {
            err = "slot steering: the bank holds no set " + std::to_string(id);
            return false;
        }
        floats += set->vectors.size();
    }
    bool ok = true;
    if (table_ == nullptr || need > capacity_)
        ok = grow(reinterpret_cast<void**>(&table_), sizeof(SlotModifier) * (size_t) need, generation_, "slot table", err);
    if (ok && (sets_ == nullptr || n_sets > n_sets_))
        ok = grow(reinterpret_cast<void**>(&sets_), sizeof(SteerSetDev) * (size_t) n_sets, generation_, "steering set table", err);
    if (ok && (plane_ == nullptr || floats > floats_))
        ok = grow(reinterpret_cast<void**>(&plane_), sizeof(float) * (size_t) std::max<uint64_t>(floats, 1), generation_,
                  "steering vectors", err);
    if (ok && (row_slots_ == nullptr || need_rows > rows_))
        ok = grow(reinterpret_cast<void**>(&row_slots_), sizeof(int32_t) * (size_t) need_rows, generation_, "row slot map", err);
    if (!ok) return false;
    if (uniform_slot_ == nullptr && !grow(reinterpret_cast<void**>(&uniform_slot_), sizeof(int32_t), generation_, "uniform slot word", err))
        return false;
    if (h_uniform_slot_ == nullptr) {
        if (cudaMallocHost(reinterpret_cast<void**>(&h_uniform_slot_), sizeof(int32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            h_uniform_slot_ = nullptr;
            err = "slot steering: pinned uniform slot word allocation failed";
            return false;
        }
        *h_uniform_slot_ = -1;
    }
    if (cudaMemset(row_slots_, 0xFF, sizeof(int32_t) * (size_t) std::max(rows_, need_rows)) != cudaSuccess ||
        cudaMemset(uniform_slot_, 0xFF, sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "slot steering: a graph replayed before a window wrote it steers nothing only when its words start at -1";
        return false;
    }
    device_ = device;
    capacity_ = std::max(capacity_, need);
    n_sets_ = std::max(n_sets_, n_sets);
    rows_ = std::max(rows_, need_rows);
    floats_ = std::max(floats_, floats);
    // the host copies; the sets' vector pointers are patched to the device plane as they go in
    std::vector<SlotModifier> host_table = slots.raw();
    host_table.resize((size_t) capacity_);
    std::vector<float> host_plane;
    host_plane.reserve((size_t) floats_);
    std::vector<SteerSetDev> host_sets((size_t) n_sets_);
    for (int32_t id = 0; id < (int32_t) bank.count(); ++id) {
        const core::SteeringVectorSet* set = bank.get(id);
        SteerSetDev& d = host_sets[(size_t) id];
        d.vectors = plane_ + host_plane.size();
        d.n_layers = set->n_layers;
        d.n_streams = set->n_streams;
        d.n_points = set->n_points;
        d.hidden = set->hidden_size;
        d.mode = set->mode & kSteerMask;
        host_plane.insert(host_plane.end(), set->vectors.begin(), set->vectors.end());
    }
    if (core::device_copy(table_, host_table.data(), sizeof(SlotModifier) * (size_t) capacity_, cudaMemcpyHostToDevice) != cudaSuccess ||
        (floats > 0 && core::device_copy(plane_, host_plane.data(), sizeof(float) * (size_t) floats, cudaMemcpyHostToDevice) != cudaSuccess) ||
        core::device_copy(sets_, host_sets.data(), sizeof(SteerSetDev) * (size_t) n_sets_, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "slot steering: the tables did not reach the card";
        return false;
    }
    return true;
}

bool SteerMirror::set_uniform_slot(int32_t slot, void* stream) const {
    if (uniform_slot_ == nullptr || h_uniform_slot_ == nullptr) return false;
    *h_uniform_slot_ = slot;
    return cudaMemcpyAsync(uniform_slot_, h_uniform_slot_, sizeof(int32_t), cudaMemcpyHostToDevice, (cudaStream_t) stream) == cudaSuccess;
}

bool SteerMirror::set_row_slots(const int32_t* slots, int rows, void* stream) const {
    if (row_slots_ == nullptr || rows < 0 || rows > rows_) return false;
    if (rows == 0) return true;
    // the caller's staging must stay as it is until the copy has run: it precedes the window's graph replay on `stream`
    return cudaMemcpyAsync(row_slots_, slots, sizeof(int32_t) * (size_t) rows, cudaMemcpyHostToDevice, (cudaStream_t) stream) == cudaSuccess;
}

}  // namespace moengine::kernels
