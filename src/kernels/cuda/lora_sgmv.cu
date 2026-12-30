// src/kernels/cuda/lora_sgmv.cu - CUDA-graph-safe per-slot LoRA mirror and arbitrary-rank SGMV shrink+expand kernel.
#include "moengine/kernels/lora_sgmv.hpp"

#include "moengine/core/device_copy.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <stdexcept>

namespace moengine::kernels {
namespace {

using moengine::core::SlotModifier;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kSharedRank = 1024;

template <class T>
__device__ __forceinline__ float load_elem(const T* p);
template <>
__device__ __forceinline__ float load_elem<float>(const float* p) { return *p; }
template <>
__device__ __forceinline__ float load_elem<__nv_bfloat16>(const __nv_bfloat16* p) { return __bfloat162float(*p); }

template <class T>
__device__ __forceinline__ void store_elem(T* p, float v);
template <>
__device__ __forceinline__ void store_elem<float>(float* p, float v) { *p = v; }
template <>
__device__ __forceinline__ void store_elem<__nv_bfloat16>(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }

template <class TOut>
__device__ __forceinline__ void copy_row(TOut* dst, const void* src, int n, LoraElem x_type) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = x_type == LoraElem::F32 ? static_cast<const float*>(src)[i]
                                                : load_elem(static_cast<const __nv_bfloat16*>(src) + i);
        store_elem(dst + i, v);
    }
}

template <class TIn, class TOut>
__global__ void __launch_bounds__(kThreads)
lora_sgmv_kernel(TOut* __restrict__ y, const TIn* __restrict__ x, const SlotModifier* __restrict__ table,
                 const float* __restrict__ slot_scale, const LoraAdapterDev* __restrict__ adapters, int32_t n_adapters,
                 int32_t module_count, int32_t module_id, int rows, int in_dim, int out_dim, int64_t x_stride,
                 int64_t y_stride, const int32_t* __restrict__ slot_of_row, const int32_t* __restrict__ uniform_slot,
                 int32_t fixed_slot, int copy_base, LoraElem x_type) {
    __shared__ float c[kSharedRank];
    const int row = (int) blockIdx.x;
    if (row >= rows) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int32_t slot = fixed_slot >= 0 ? fixed_slot
                                         : (slot_of_row != nullptr ? slot_of_row[row]
                                                                   : (uniform_slot != nullptr ? *uniform_slot : -1));
    TOut* const yrow = y + (int64_t) row * y_stride;
    const TIn* const xrow = x + (int64_t) row * x_stride;

    bool base = slot < 0 || table == nullptr || slot_scale == nullptr || adapters == nullptr;
    int32_t lora_id = -1;
    float request_scale = 0.0f;
    if (!base) {
        const SlotModifier m = table[slot];
        lora_id = m.lora_id;
        if (lora_id < 0 || lora_id >= n_adapters) {
            base = true;
        } else {
            request_scale = slot_scale[slot];
            if (request_scale == 0.0f) base = true;
        }
    }
    if (base) {
        if (copy_base) copy_row(yrow, xrow, out_dim, x_type);
        return;
    }
    const LoraAdapterDev ad = adapters[lora_id];
    if (ad.plane == nullptr || ad.modules == nullptr || module_id < 0 || module_id >= module_count ||
        module_id >= ad.n_modules) {
        if (copy_base) copy_row(yrow, xrow, out_dim, x_type);
        return;   // this adapter does not hold this module
    }
    const LoraModuleDev mod = ad.modules[module_id];
    if (mod.rank <= 0 || mod.in_dim != in_dim || mod.out_dim != out_dim) {
        if (copy_base) copy_row(yrow, xrow, out_dim, x_type);
        return;
    }
    const float* const a_base = ad.plane + mod.a_off;
    const float* const b_base = ad.plane + mod.b_off;
    const float s = request_scale * ad.scale;

    if (mod.rank <= kSharedRank) {
        // Fast path: the whole rank vector in shared memory, one expand pass.
        for (int k = warp; k < mod.rank; k += kWarps) {
            const float* const a = a_base + (int64_t) k * in_dim;
            float acc = 0.0f;
            for (int i = lane; i < in_dim; i += 32) acc = fmaf(load_elem(xrow + i), a[i], acc);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
            if (lane == 0) c[k] = acc;
        }
        __syncthreads();
        for (int o = tid; o < out_dim; o += blockDim.x) {
            const float* const b = b_base + (int64_t) o * mod.rank;
            float delta = 0.0f;
            for (int r = 0; r < mod.rank; ++r) delta = fmaf(b[r], c[r], delta);
            const float base_v = load_elem(yrow + o);
            store_elem(yrow + o, fmaf(s, delta, base_v));
        }
        return;
    }
    // Arbitrary rank fallback: rank tiles are chunked; each output owns one thread and accumulates in fp32 once.
    for (int o0 = 0; o0 < out_dim; o0 += blockDim.x) {
        const int o = o0 + tid;
        float delta = 0.0f;
        for (int t0 = 0; t0 < mod.rank; t0 += kSharedRank) {
            const int nt = kSharedRank < mod.rank - t0 ? kSharedRank : mod.rank - t0;
            for (int k = warp; k < nt; k += kWarps) {
                const float* const a = a_base + (int64_t) (t0 + k) * in_dim;
                float acc = 0.0f;
                for (int i = lane; i < in_dim; i += 32) acc = fmaf(load_elem(xrow + i), a[i], acc);
#pragma unroll
                for (int sft = 16; sft > 0; sft >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, sft);
                if (lane == 0) c[k] = acc;
            }
            __syncthreads();
            if (o < out_dim) {
                const float* const b = b_base + (int64_t) o * mod.rank + t0;
                for (int k = 0; k < nt; ++k) delta = fmaf(b[k], c[k], delta);
            }
            __syncthreads();
        }
        if (o < out_dim) {
            const float base_v = load_elem(yrow + o);
            store_elem(yrow + o, fmaf(s, delta, base_v));
        }
    }
}

template <class TIn, class TOut>
void launch_typed(void* y, const void* x, int rows, int in_dim, int out_dim, int64_t x_stride, int64_t y_stride,
                  const SlotModifier* table, const float* slot_scale, const LoraAdapterDev* adapters,
                  int32_t n_adapters, int32_t module_count, int32_t module_id, int32_t fixed_slot,
                  const int32_t* slot_of_row, const int32_t* uniform_slot, bool copy_base, void* stream) {
    lora_sgmv_kernel<TIn, TOut><<<(unsigned) rows, kThreads, 0, (cudaStream_t) stream>>>(
        static_cast<TOut*>(y), static_cast<const TIn*>(x), table, slot_scale, adapters, n_adapters, module_count,
        module_id, rows, in_dim, out_dim, x_stride, y_stride, slot_of_row, uniform_slot, fixed_slot, copy_base ? 1 : 0,
        std::is_same_v<TIn, float> ? LoraElem::F32 : LoraElem::BF16);
}

bool grow_dev(void** p, size_t bytes, uint64_t& generation, bool& reallocated, const char* what, std::string& err) {
    cudaFree(*p);
    *p = nullptr;
    ++generation;
    reallocated = true;
    if (cudaMalloc(p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        (void) cudaGetLastError();
        *p = nullptr;
        err = std::string("lora mirror: the ") + what + " allocation failed";
        return false;
    }
    return true;
}

}  // namespace

bool LoraMirror::upload_factors(const core::LoraPool& pool, std::string& err) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "lora mirror: no device to mirror onto";
        return false;
    }
    if (table_ != nullptr && device_ != device) destroy();
    device_ = device;

    std::vector<std::string> names = module_names_;
    std::unordered_map<std::string, int32_t> ids = module_ids_;
    bool new_names = false;
    for (int32_t id = 0; id < (int32_t) pool.adapter_count(); ++id) {
        const std::vector<core::LoraTensor>* ts = pool.tensors(id);
        if (ts == nullptr) continue;
        for (const core::LoraTensor& t : *ts) {
            if (ids.find(t.module) == ids.end()) {
                const int32_t mid = (int32_t) names.size();
                ids.emplace(t.module, mid);
                names.push_back(t.module);
                new_names = true;
            }
        }
    }
    const int32_t n_adapters = (int32_t) pool.adapter_count();
    const int32_t n_mod = std::max<int32_t>(1, (int32_t) names.size());
    const bool semantic_change = new_names || n_adapters != n_adapters_ ||
                                 names.size() != module_names_.size() ||
                                 pool.tensor_epoch() != uploaded_tensor_epoch_;
    if (!semantic_change && adapters_ != nullptr && modules_ != nullptr && (plane_ != nullptr || host_plane_.empty()) &&
        pool.tensor_epoch() == uploaded_tensor_epoch_) {
        module_names_ = std::move(names);
        module_ids_ = std::move(ids);
        module_count_ = (int32_t) module_names_.size();
        refresh_active();
        return true;
    }

    // Flatten every adapter's present modules into `[adapter][global module]` descriptors and one float plane.
    host_plane_.clear();
    std::vector<LoraModuleDev> mods((size_t) n_adapters * (size_t) n_mod);
    std::vector<LoraAdapterDev> ads((size_t) n_adapters);
    for (int32_t id = 0; id < n_adapters; ++id) {
        const std::vector<core::LoraTensor>* ts = pool.tensors(id);
        if (ts == nullptr) continue;
        for (const core::LoraTensor& t : *ts) {
            const auto it = ids.find(t.module);
            if (it == ids.end()) continue;
            if (it->second >= n_mod) continue;
            LoraModuleDev& m = mods[(size_t) id * (size_t) n_mod + (size_t) it->second];
            m = LoraModuleDev{};
            m.rank = t.rank;
            m.in_dim = t.in_dim;
            m.out_dim = t.out_dim;
            m.a_off = (int64_t) host_plane_.size();
            host_plane_.insert(host_plane_.end(), t.a.begin(), t.a.end());
            m.b_off = (int64_t) host_plane_.size();
            host_plane_.insert(host_plane_.end(), t.b.begin(), t.b.end());
        }
    }

    bool reallocated = false;
    bool realloc_any = false;
    size_t next_plane_floats = plane_floats_;
    int32_t next_modules_cap = modules_capacity_;
    int32_t next_adapters_cap = adapters_capacity_;
    if (host_plane_.size() > plane_floats_ || (plane_ == nullptr && !host_plane_.empty())) {
        if (!grow_dev(reinterpret_cast<void**>(&plane_), sizeof(float) * std::max<size_t>(host_plane_.size(), 1), generation_,
                      reallocated, "LoRA factor plane", err))
            return false;
        next_plane_floats = host_plane_.size();
        realloc_any = true;
    }
    if (modules_ == nullptr || (int32_t) mods.size() > modules_capacity_) {
        if (!grow_dev(reinterpret_cast<void**>(&modules_), sizeof(LoraModuleDev) * (size_t) std::max<size_t>(mods.size(), 1),
                      generation_, reallocated, "LoRA module table", err))
            return false;
        next_modules_cap = (int32_t) mods.size();
        realloc_any = true;
    }
    if (adapters_ == nullptr || n_adapters > adapters_capacity_) {
        const int32_t cap = std::max<int32_t>(1, n_adapters);
        if (!grow_dev(reinterpret_cast<void**>(&adapters_), sizeof(LoraAdapterDev) * (size_t) cap, generation_, reallocated,
                      "LoRA adapter table", err))
            return false;
        next_adapters_cap = cap;
        realloc_any = true;
    }
    plane_floats_ = next_plane_floats;
    modules_capacity_ = next_modules_cap;
    adapters_capacity_ = next_adapters_cap;
    host_modules_ = std::move(mods);
    for (int32_t id = 0; id < n_adapters; ++id) {
        LoraAdapterDev& d = ads[(size_t) id];
        d = LoraAdapterDev{};
        d.plane = plane_;
        d.modules = modules_ + (size_t) id * (size_t) n_mod;
        d.n_modules = n_mod;
        d.scale = pool.adapter_scale(id);
    }
    host_adapters_ = std::move(ads);
    if ((!host_plane_.empty() &&
         core::device_copy(plane_, host_plane_.data(), host_plane_.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) ||
        (!host_modules_.empty() &&
         core::device_copy(modules_, host_modules_.data(), host_modules_.size() * sizeof(LoraModuleDev), cudaMemcpyHostToDevice) !=
             cudaSuccess) ||
        (!host_adapters_.empty() &&
         core::device_copy(adapters_, host_adapters_.data(), host_adapters_.size() * sizeof(LoraAdapterDev),
                           cudaMemcpyHostToDevice) != cudaSuccess)) {
        err = "lora mirror: the adapter factors did not reach the card";
        return false;
    }
    module_names_ = std::move(names);
    module_ids_ = std::move(ids);
    module_count_ = (int32_t) module_names_.size();
    n_adapters_ = n_adapters;
    uploaded_tensor_epoch_ = pool.tensor_epoch();
    if (realloc_any || semantic_change || reallocated) ++epoch_;
    refresh_active();
    return true;
}

void LoraMirror::refresh_active() {
    active_ = false;
    for (size_t i = 0; i < host_table_.size(); ++i) {
        const int32_t lid = host_table_[i].lora_id;
        const float sc = i < host_scales_.size() ? host_scales_[i] : 1.0f;
        if (lid >= 0 && sc != 0.0f) {
            active_ = true;
            return;
        }
    }
}

bool LoraMirror::upload_table(const core::ModifierTable& slots, std::string& err) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "lora mirror: no device to mirror onto";
        return false;
    }
    if (table_ != nullptr && device_ != device) destroy();
    device_ = device;
    const int32_t need = std::max<int32_t>(1, slots.capacity());
    for (const SlotModifier& m : slots.raw()) {
        if (m.lora_id >= 0 && m.lora_id >= n_adapters_) {
            err = "lora mirror: a slot names LoRA adapter " + std::to_string(m.lora_id) +
                  ", which the pool does not hold";
            return false;
        }
    }
    if (!ensure_uniform(err)) return false;
    bool realloc = false;
    bool realloc_any = false;
    if (table_ == nullptr || need > capacity_) {
        if (!grow_dev(reinterpret_cast<void**>(&table_), sizeof(SlotModifier) * (size_t) need, generation_, realloc,
                      "slot table", err))
            return false;
        if (!grow_dev(reinterpret_cast<void**>(&slot_scale_), sizeof(float) * (size_t) need, generation_, realloc,
                      "slot scale table", err))
            return false;
        capacity_ = need;
        realloc_any = true;
    }
    host_table_ = slots.raw();
    host_table_.resize((size_t) capacity_);
    if ((int32_t) host_scales_.size() < capacity_) host_scales_.resize((size_t) capacity_, 1.0f);
    n_slots_in_ = slots.capacity();
    if (core::device_copy(table_, host_table_.data(), sizeof(SlotModifier) * (size_t) capacity_, cudaMemcpyHostToDevice) !=
            cudaSuccess ||
        core::device_copy(slot_scale_, host_scales_.data(), sizeof(float) * (size_t) capacity_, cudaMemcpyHostToDevice) !=
            cudaSuccess) {
        err = "lora mirror: the slot table did not reach the card";
        return false;
    }
    if (realloc || realloc_any) ++epoch_;
    refresh_active();
    return true;
}

bool LoraMirror::ensure_rows(int rows, std::string& err) {
    const int32_t need_rows = std::max(1, rows);
    if (row_slots_ == nullptr || need_rows > rows_) {
        bool realloc = false;
        if (!grow_dev(reinterpret_cast<void**>(&row_slots_), sizeof(int32_t) * (size_t) need_rows, generation_, realloc,
                      "row slot map", err))
            return false;
        rows_ = std::max(rows_, need_rows);
        ++epoch_;
    }
    if (cudaMemset(row_slots_, 0xFF, sizeof(int32_t) * (size_t) rows_) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "lora mirror: the row slot map could not be initialized";
        return false;
    }
    return true;
}

bool LoraMirror::ensure_uniform(std::string& err) {
    if (uniform_slot_ == nullptr) {
        bool realloc = false;
        if (!grow_dev(reinterpret_cast<void**>(&uniform_slot_), sizeof(int32_t), generation_, realloc, "uniform slot word",
                      err))
            return false;
        if (cudaMemset(uniform_slot_, 0xFF, sizeof(int32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lora mirror: the uniform slot word could not be initialized";
            return false;
        }
        ++epoch_;
    }
    if (h_uniform_slot_ == nullptr) {
        if (cudaMallocHost(reinterpret_cast<void**>(&h_uniform_slot_), sizeof(int32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            h_uniform_slot_ = nullptr;
            err = "lora mirror: pinned uniform slot word allocation failed";
            return false;
        }
        *h_uniform_slot_ = -1;
    }
    return true;
}

bool LoraMirror::upload(const core::ModifierTable& slots, const core::LoraPool& pool, int rows, std::string& err) {
    if (!upload_factors(pool, err)) return false;
    if (!ensure_uniform(err)) return false;
    if (!ensure_rows(rows, err)) return false;
    return upload_table(slots, err);
}

void LoraMirror::observe(const core::ModifierTable& slots) {
    host_table_ = slots.raw();
    host_table_.resize((size_t) std::max<int32_t>(std::max<int32_t>(1, slots.capacity()), (int32_t) host_table_.size()));
    if ((int32_t) host_scales_.size() < (int32_t) host_table_.size()) host_scales_.resize(host_table_.size(), 1.0f);
    refresh_active();
}

bool LoraMirror::set_slot_scale(int32_t slot, float scale) {
    if (slot < 0) return false;
    if ((int32_t) host_scales_.size() <= slot) host_scales_.resize((size_t) slot + 1, 1.0f);
    host_scales_[(size_t) slot] = scale;
    if (slot_scale_ != nullptr && slot < capacity_) {
        if (core::device_copy(slot_scale_ + slot, &scale, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    refresh_active();
    return true;
}

bool LoraMirror::set_uniform_slot(int32_t slot, void* stream) const {
    if (uniform_slot_ == nullptr || h_uniform_slot_ == nullptr) return false;
    *h_uniform_slot_ = slot;
    return cudaMemcpyAsync(uniform_slot_, h_uniform_slot_, sizeof(int32_t), cudaMemcpyHostToDevice, (cudaStream_t) stream) ==
           cudaSuccess;
}

bool LoraMirror::set_row_slots(const int32_t* slots, int rows, void* stream) const {
    if (row_slots_ == nullptr || rows < 0 || rows > rows_) return false;
    if (rows == 0) return true;
    return cudaMemcpyAsync(row_slots_, slots, sizeof(int32_t) * (size_t) rows, cudaMemcpyHostToDevice, (cudaStream_t) stream) ==
           cudaSuccess;
}

int32_t LoraMirror::module_id(const std::string& canonical_name) const {
    const auto it = module_ids_.find(canonical_name);
    return it == module_ids_.end() ? -1 : it->second;
}

void LoraMirror::destroy() {
    if (table_ == nullptr && slot_scale_ == nullptr && adapters_ == nullptr && modules_ == nullptr && plane_ == nullptr &&
        row_slots_ == nullptr && uniform_slot_ == nullptr)
        return;
    int prev = 0;
    const bool known = cudaGetDevice(&prev) == cudaSuccess;
    (void) cudaSetDevice(device_);
    cudaFree(table_);
    cudaFree(slot_scale_);
    cudaFree(adapters_);
    cudaFree(modules_);
    cudaFree(plane_);
    cudaFree(row_slots_);
    cudaFree(uniform_slot_);
    if (h_uniform_slot_ != nullptr) cudaFreeHost(h_uniform_slot_);
    if (known) (void) cudaSetDevice(prev);
    (void) cudaGetLastError();
    table_ = nullptr;
    slot_scale_ = nullptr;
    adapters_ = nullptr;
    modules_ = nullptr;
    plane_ = nullptr;
    row_slots_ = nullptr;
    uniform_slot_ = nullptr;
    h_uniform_slot_ = nullptr;
    capacity_ = rows_ = n_adapters_ = n_slots_in_ = module_count_ = 0;
    modules_capacity_ = adapters_capacity_ = 0;
    plane_floats_ = 0;
    device_ = 0;
    active_ = false;
    host_table_.clear();
    host_scales_.clear();
    host_modules_.clear();
    host_adapters_.clear();
    host_plane_.clear();
    module_names_.clear();
    module_ids_.clear();
    uploaded_tensor_epoch_ = ~0ull;
}

void lora_sgmv_delta(void* y, const void* x, int rows, int in_dim, int out_dim, int64_t x_stride, int64_t y_stride,
                     const core::SlotModifier* table, const float* slot_scale, const LoraAdapterDev* adapters,
                     int32_t n_adapters, int32_t module_count, int32_t module_id, int32_t fixed_slot,
                     const int32_t* slot_of_row, const int32_t* uniform_slot, LoraElem x_type, LoraElem y_type,
                     bool copy_base, void* stream) {
    if (rows <= 0 || in_dim <= 0 || out_dim <= 0 || y == nullptr || x == nullptr) return;
    if (copy_base && (x_type != y_type)) {
        throw std::invalid_argument("lora_sgmv_delta: copy_base needs matching element types");
    }
    if (x_type == LoraElem::F32 && y_type == LoraElem::F32) {
        launch_typed<float, float>(y, x, rows, in_dim, out_dim, x_stride, y_stride, table, slot_scale, adapters, n_adapters,
                                   module_count, module_id, fixed_slot, slot_of_row, uniform_slot, copy_base, stream);
    } else if (x_type == LoraElem::F32 && y_type == LoraElem::BF16) {
        launch_typed<float, __nv_bfloat16>(y, x, rows, in_dim, out_dim, x_stride, y_stride, table, slot_scale, adapters,
                                           n_adapters, module_count, module_id, fixed_slot, slot_of_row, uniform_slot,
                                           copy_base, stream);
    } else if (x_type == LoraElem::BF16 && y_type == LoraElem::F32) {
        launch_typed<__nv_bfloat16, float>(y, x, rows, in_dim, out_dim, x_stride, y_stride, table, slot_scale, adapters,
                                           n_adapters, module_count, module_id, fixed_slot, slot_of_row, uniform_slot,
                                           copy_base, stream);
    } else {
        launch_typed<__nv_bfloat16, __nv_bfloat16>(y, x, rows, in_dim, out_dim, x_stride, y_stride, table, slot_scale,
                                                   adapters, n_adapters, module_count, module_id, fixed_slot, slot_of_row,
                                                   uniform_slot, copy_base, stream);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("lora_sgmv_delta: ") + cudaGetErrorString(e));
}

void lora_sgmv_delta(const LoraMirror& mirror, void* y, const void* x, int rows, int in_dim, int out_dim,
                     int64_t x_stride, int64_t y_stride, int32_t module_id, int32_t fixed_slot,
                     const int32_t* slot_of_row, const int32_t* uniform_slot, LoraElem x_type, LoraElem y_type,
                     bool copy_base, void* stream) {
    lora_sgmv_delta(y, x, rows, in_dim, out_dim, x_stride, y_stride, mirror.table(), mirror.slot_scale(),
                    mirror.adapters(), mirror.adapter_count(), mirror.module_count(), module_id, fixed_slot, slot_of_row,
                    uniform_slot, x_type, y_type, copy_base, stream);
}

}  // namespace moengine::kernels
