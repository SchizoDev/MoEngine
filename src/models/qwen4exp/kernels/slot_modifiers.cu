// src/models/qwen4exp/kernels/slot_modifiers.cu - see include/moengine/models/qwen4exp/kernels/slot_modifiers.hpp.
#include "moengine/core/device_copy.hpp"
#include "moengine/models/qwen4exp/kernels/slot_modifiers.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <vector>

namespace moengine::kernels {
namespace {

using moengine::core::SlotModifier;

constexpr int THREADS = 256;
constexpr int MAXK = 32;   // hidden up to THREADS * MAXK: the row stays in registers between the reduce and the update
constexpr int kDevices = 64;
constexpr uint32_t kSteerMask = moengine::core::kSteerProjectOut | moengine::core::kSteerAdditive;

/// One registered steering set on the device: its vectors `[n_layers, hidden]` and where they apply.
struct SteerSetDev {
    const float* vectors = nullptr;
    int32_t n_layers = 0, hidden = 0;
    uint32_t mode = 0;
};

/// Everything one device holds for the modifier path.  A split device gets its own copy (`replicate`).
struct Device {
    SlotModifier* table = nullptr;
    int32_t* uniform_slot = nullptr;   ///< the slot of every row when a caller passes no per-row map
    int32_t capacity = 0;
    SteerSetDev* steering = nullptr;
    float* steering_plane = nullptr;
    int32_t n_sets = 0;
    size_t steering_floats = 0;
};

Device g_dev[kDevices];

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}

void free_device(Device& d) {
    if (d.table != nullptr) cudaFree(d.table);
    if (d.uniform_slot != nullptr) cudaFree(d.uniform_slot);
    if (d.steering != nullptr) cudaFree(d.steering);
    if (d.steering_plane != nullptr) cudaFree(d.steering_plane);
    d = Device{};
}

cudaStream_t as_stream(void* s) { return s == nullptr ? nullptr : static_cast<cudaStream_t>(s); }

bool grow(int32_t want, int32_t& have, void** ptr, size_t bytes) {
    if (bytes == 0) return true;
    if (*ptr != nullptr && have >= want) return true;
    if (*ptr != nullptr) cudaFree(*ptr);
    *ptr = nullptr;
    if (cudaMalloc(ptr, bytes) != cudaSuccess) return false;
    have = want;
    return true;
}

// ---- the kernels

// the fused hyper-connection read's gate (fused_gr.cu), so a write done here is bitwise the one it would have folded
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// Layer `layer`'s steering on one residual row of `hc` streams per block.  Both modes are fused: the block reads the
// row's slot's descriptor and picks project-out (`h - alpha (h . r) r`) or additive (`h + alpha v`); a base slot returns
// at once, unless the caller folded its residual write in here (`write`), which every row takes.
__global__ void steer_hc_kernel(float* __restrict__ R, const SlotModifier* __restrict__ table,
                                const SteerSetDev* __restrict__ sets, const int32_t* __restrict__ slot_of_row,
                                const int32_t* __restrict__ uniform_slot, int32_t layer, int64_t hidden, int64_t r_ld,
                                int hc, const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                                int64_t inj_ld, int write) {
    const int c = blockIdx.x;
    const int64_t t = blockIdx.y;
    float* row = R + t * r_ld + (int64_t) c * hidden;
    const int32_t slot = slot_of_row != nullptr ? slot_of_row[t] : (uniform_slot != nullptr ? *uniform_slot : -1);
    const SlotModifier m = table[slot >= 0 ? slot : 0];
    // the row's mode and direction (one row per block, so the branch is uniform)
    uint32_t mode = 0;
    const float* v = nullptr;
    if (slot >= 0 && m.steer_id >= 0 && m.steer_alpha != 0.0f) {
        const SteerSetDev s = sets[m.steer_id];
        if (layer >= 0 && layer < s.n_layers && s.hidden == hidden) {
            mode = ((m.flags & kSteerMask) != 0 ? (m.flags & kSteerMask) : s.mode) & kSteerMask;
            v = s.vectors + (int64_t) layer * hidden;
        }
    }
    const bool steer = mode != 0;
    if (!steer && !write) return;
    // the pending residual write, folded (the next read would have applied it) - every row takes it
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float x[MAXK];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < hidden) {
            float xv = row[d];
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if (steer && (mode & moengine::core::kSteerProjectOut)) dot = fmaf(xv, v[d], dot);
        }
    }
    if (steer && (mode & moengine::core::kSteerProjectOut)) {
        __shared__ float part[THREADS / 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        dot = part[0] * m.steer_alpha;   // alpha (h . r): the row's own coefficient
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < hidden) {
            float xv = x[k];
            if (steer) {
                if (mode & moengine::core::kSteerProjectOut) xv = fmaf(-dot, v[d], xv);
                else xv += m.steer_alpha * v[d];
            }
            row[d] = xv;
        }
    }
}

}  // namespace

// ------------------------------------------------------------------------------------------------ host copies

struct SlotModifierTable::SteeringDev {
    std::vector<float> plane;          ///< every set's vectors, in registration order
    std::vector<size_t> offsets;       ///< where each set starts (floats)
    std::vector<SteerSetDev> sets;     ///< n_layers/hidden/mode per set (vectors patched per device)
};

SlotModifierTable::SlotModifierTable(int32_t max_slots)
    : capacity_(max_slots > 0 ? max_slots : 32), steering_(new SteeringDev) {
    table_.assign((size_t) capacity_, SlotModifier{});
}

SlotModifierTable::~SlotModifierTable() {
    delete steering_;
}

bool SlotModifierTable::upload(const moengine::core::ModifierTable& host, void* stream, std::string& err) {
    if (host.capacity() > capacity_) {
        err = "slot modifiers: the table holds more slots than the device mirror";
        return false;
    }
    for (const SlotModifier& m : host.raw()) {
        if (m.steer_id >= (int32_t) steering_->sets.size()) {
            err = "slot modifiers: a slot names a set or adapter the device does not hold";
            return false;
        }
    }
    if (!lora_.upload_table(host, err)) return false;
    Device& d = g_dev[cur_device()];
    if (d.table != nullptr && d.capacity < capacity_) {
        cudaFree(d.table);
        d.table = nullptr;
    }
    if (d.table == nullptr) {
        if (cudaMalloc(&d.table, sizeof(SlotModifier) * (size_t) capacity_) != cudaSuccess) {
            err = "slot modifiers: the table allocation failed";
            return false;
        }
        d.capacity = capacity_;
    }
    table_ = host.raw();
    table_.resize((size_t) capacity_);
    any_active_ = host.has_any_active();
    steer_active_ = host.has_any_active_steering();
    if (moengine::core::device_copy(d.table, table_.data(), sizeof(SlotModifier) * (size_t) capacity_,
                                  cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "slot modifiers: the table copy failed";
        return false;
    }
    (void) stream;
    return true;
}

void SlotModifierTable::observe(const moengine::core::ModifierTable& host) {
    table_ = host.raw();
    table_.resize((size_t) capacity_);
    any_active_ = host.has_any_active();
    steer_active_ = host.has_any_active_steering();
    lora_.observe(host);
}

bool SlotModifierTable::slot_steers(int32_t slot) const {
    if (slot < 0 || slot >= capacity_) return false;
    const SlotModifier& m = table_[(size_t) slot];
    if (m.steer_id < 0 || m.steer_alpha == 0.0f) return false;
    if (m.steer_id >= (int32_t) steering_->sets.size()) return false;
    const uint32_t mode = ((m.flags & kSteerMask) != 0 ? (m.flags & kSteerMask) : steering_->sets[(size_t) m.steer_id].mode) &
                          kSteerMask;
    return mode != 0;
}

bool SlotModifierTable::set_uniform_slot(int32_t slot, void* stream) {
    uniform_slot_host_ = slot;
    Device& d = g_dev[cur_device()];
    if (d.uniform_slot == nullptr) {
        if (cudaMalloc(&d.uniform_slot, sizeof(int32_t)) != cudaSuccess) {
            d.uniform_slot = nullptr;
            return false;
        }
    }
    const bool ok = cudaMemcpyAsync(d.uniform_slot, &uniform_slot_host_, sizeof(int32_t), cudaMemcpyHostToDevice,
                                    as_stream(stream)) == cudaSuccess;
    if (!ok) return false;
    (void) lora_.set_uniform_slot(slot, stream);   // the LoRA mirror's own word (no-op before its upload)
    return true;
}

bool steering_active() { return slot_modifiers().steering_active(); }

bool lora_active() { return slot_modifiers().lora_active(); }

uint64_t lora_epoch() { return slot_modifiers().lora_epoch(); }

bool SlotModifierTable::set_lora_scale(int32_t slot, float scale) {
    if (slot < 0 || slot >= capacity_) return false;
    return lora_.set_slot_scale(slot, scale);
}

bool SlotModifierTable::upload_steering(const moengine::core::SteeringBank& bank, void* stream, std::string& err) {
    SteeringDev& s = *steering_;
    s.plane.clear();
    s.offsets.clear();
    s.sets.clear();
    for (int32_t id = 0; id < (int32_t) bank.count(); ++id) {
        const moengine::core::SteeringVectorSet* set = bank.get(id);
        if (set == nullptr) { err = "slot modifiers: a steering set is missing"; return false; }
        s.offsets.push_back(s.plane.size());
        s.plane.insert(s.plane.end(), set->vectors.begin(), set->vectors.end());
        SteerSetDev dev;
        dev.n_layers = set->n_layers;
        dev.hidden = set->hidden_size;
        dev.mode = set->mode & kSteerMask;
        s.sets.push_back(dev);
    }
    if (s.sets.empty()) return true;
    Device& d = g_dev[cur_device()];
    if (!grow((int32_t) s.sets.size(), d.n_sets, reinterpret_cast<void**>(&d.steering),
              sizeof(SteerSetDev) * s.sets.size())) {
        err = "slot modifiers: the steering table allocation failed";
        return false;
    }
    if (d.steering_plane == nullptr || d.steering_floats < s.plane.size()) {
        if (d.steering_plane != nullptr) cudaFree(d.steering_plane);
        d.steering_plane = nullptr;
        if (cudaMalloc(&d.steering_plane, s.plane.size() * sizeof(float)) != cudaSuccess) {
            err = "slot modifiers: the steering vectors allocation failed";
            return false;
        }
        d.steering_floats = s.plane.size();
    }
    std::vector<SteerSetDev> host_sets = s.sets;
    for (size_t i = 0; i < host_sets.size(); ++i) host_sets[i].vectors = d.steering_plane + s.offsets[i];
    if (moengine::core::device_copy(d.steering_plane, s.plane.data(), s.plane.size() * sizeof(float),
                                  cudaMemcpyHostToDevice) != cudaSuccess ||
        moengine::core::device_copy(d.steering, host_sets.data(), sizeof(SteerSetDev) * host_sets.size(),
                                  cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "slot modifiers: the steering table copy failed";
        return false;
    }
    (void) stream;
    return true;
}

bool SlotModifierTable::upload_lora(const moengine::core::LoraPool& pool, void* stream, std::string& err) {
    (void) stream;
    return lora_.upload_factors(pool, err);
}

bool SlotModifierTable::replicate(std::string& err) {
    // A second device uploads the same host copies: `upload`, `upload_steering` and `upload_lora` rebuild their
    // device descriptors from the host state, which is what a split's stage does between windows.
    Device& d = g_dev[cur_device()];
    if (d.table == nullptr) {
        err = "slot modifiers: nothing was uploaded yet";
        return false;
    }
    return true;
}

const SlotModifier* SlotModifierTable::device() const { return g_dev[cur_device()].table; }

bool SlotModifierTable::resident() const { return device() != nullptr; }

void steer_residual(float* h, int64_t rows, int64_t stride, int64_t hidden_size, int32_t layer,
                    const int32_t* slot_of_row, void* stream) {
    steer_residual_hc(h, rows, stride, hidden_size, 1, layer, slot_of_row, nullptr, 0, nullptr, 0, false, stream);
}

void steer_residual_hc(float* R, int64_t rows, int64_t r_ld, int64_t hidden_size, int64_t hc, int32_t layer,
                       const int32_t* slot_of_row, const float* bo, int64_t bo_ld, const float* inj, int64_t inj_ld,
                       bool write, void* stream) {
    if (rows <= 0 || hidden_size <= 0 || hidden_size > THREADS * MAXK || hc <= 0) return;
    const Device& d = g_dev[cur_device()];
    if (d.table == nullptr || d.steering == nullptr)
        throw std::runtime_error("steer_residual_hc: no modifier table on this device");
    if (slot_of_row == nullptr && d.uniform_slot == nullptr && !write) return;   // no slot to read: nothing to steer
    const dim3 grid((unsigned) hc, (unsigned) rows);
    steer_hc_kernel<<<grid, THREADS, 0, as_stream(stream)>>>(R, d.table, d.steering, slot_of_row, d.uniform_slot, layer,
                                                            hidden_size, r_ld, (int) hc, bo, bo_ld, inj, inj_ld,
                                                            write ? 1 : 0);
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("steer_residual_hc: launch failed");
}

void lora_delta(float* y, const float* x, int64_t rows, int64_t in_dim, int64_t out_dim, int64_t y_stride,
                const int32_t* slot_of_row, int32_t module, bool copy_base, void* stream) {
    if (rows <= 0 || in_dim <= 0 || out_dim <= 0) return;
    const LoraMirror& m = slot_modifiers().lora_mirror();
    if (m.table() == nullptr || m.adapters() == nullptr)
        throw std::runtime_error("lora_delta: no modifier table on this device");
    if (rows > 2147483647LL || in_dim > 2147483647LL || out_dim > 2147483647LL)
        throw std::invalid_argument("lora_delta: extents out of range");
    lora_sgmv_delta(y, x, (int) rows, (int) in_dim, (int) out_dim, in_dim, y_stride, m.table(), m.slot_scale(),
                    m.adapters(), m.adapter_count(), m.module_count(), module, -1, slot_of_row,
                    slot_of_row == nullptr ? m.uniform_slot() : nullptr, LoraElem::F32, LoraElem::F32, copy_base,
                    stream);
}

void lora_delta_typed(const void* x, void* y, int64_t rows, int64_t in_dim, int64_t out_dim, int64_t x_stride,
                      int64_t y_stride, const int32_t* slot_of_row, int32_t module, LoraElem x_type, LoraElem y_type,
                      void* stream) {
    if (rows <= 0 || in_dim <= 0 || out_dim <= 0) return;
    const LoraMirror& m = slot_modifiers().lora_mirror();
    if (m.table() == nullptr || m.adapters() == nullptr)
        throw std::runtime_error("lora_delta_typed: no modifier table on this device");
    if (rows > 2147483647LL || in_dim > 2147483647LL || out_dim > 2147483647LL)
        throw std::invalid_argument("lora_delta_typed: extents out of range");
    lora_sgmv_delta(y, x, (int) rows, (int) in_dim, (int) out_dim, x_stride, y_stride, m.table(), m.slot_scale(),
                    m.adapters(), m.adapter_count(), m.module_count(), module, -1, slot_of_row,
                    slot_of_row == nullptr ? m.uniform_slot() : nullptr, x_type, y_type, false, stream);
}

SlotModifierTable& slot_modifiers(int32_t slots) {
    static SlotModifierTable table(slots > 0 ? slots : kSlotModifierDefaultSlots);
    return table;
}

void slot_modifiers_release() {
    for (Device& d : g_dev) free_device(d);
    slot_modifiers().lora_mirror().destroy();
}

}  // namespace moengine::kernels
