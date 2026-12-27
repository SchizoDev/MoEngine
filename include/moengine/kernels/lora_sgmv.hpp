// include/moengine/kernels/lora_sgmv.hpp - CUDA-graph-safe per-slot LoRA: fixed device table/factor slabs and an
// arbitrary-rank shrink+expand (SGMV) kernel that leaves base slots bitwise untouched.
//
// The mirror copies the server's per-slot `SlotModifier` table, each slot's request scale, the adapter descriptors and
// the flattened A/B factor slabs onto the current device once (outside any capture); a captured window then reads any
// live mix of base and LoRA slots through those fixed addresses.  Whether ANY slot carries a LoRA decides the shape of
// a graph: a model checks `active()` before every window and drops graphs captured in the other state, exactly as
// `SteerMirror` does for steering.  A base slot (lora_id < 0), a zero request scale, or an adapter without the module
// makes the kernel return without writing a byte, so base rows stay bitwise identical.
#pragma once

#include "moengine/core/slot_modifiers.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace moengine::kernels {

/// Activation element type for the SGMV delta kernel.
enum class LoraElem : uint8_t { F32 = 0, BF16 = 1 };

/// One adapter module's factors inside the adapter's plane: A [rank, in_dim] then B [out_dim, rank], float32.
struct LoraModuleDev {
    int64_t a_off = 0, b_off = 0;
    int32_t rank = 0, in_dim = 0, out_dim = 0;
    int32_t pad = 0;
};

/// One adapter on the device: its module descriptors (one per global module id, rank 0 when absent) and alpha/rank.
struct LoraAdapterDev {
    const float* plane = nullptr;
    const LoraModuleDev* modules = nullptr;
    int32_t n_modules = 0, pad = 0;
    float scale = 1.0f;   ///< alpha / rank, folded once into every delta
    float pad2[3] = {};
};

/// Device mirror of the per-slot modifier table + request scales and the LoraPool's factors.  One per card a model
/// runs LoRA on; every buffer is allocated once and never moves while captured graphs hold its address.
class LoraMirror {
public:
    LoraMirror() = default;
    ~LoraMirror() { destroy(); }
    LoraMirror(const LoraMirror&) = delete;
    LoraMirror& operator=(const LoraMirror&) = delete;

    /// Copies the adapter factors first, then the slot table/scales, and reserves the fixed row-slot map for at most
    /// `rows` rows.  Runs between windows with the streams idle.  False with `err` on a bad slot id or allocation/copy
    /// failure.
    bool upload(const core::ModifierTable& slots, const core::LoraPool& pool, int rows, std::string& err);
    /// Copies/updates only the adapter factor slabs and module maps (re-uploads when the pool's tensor epoch changes).
    bool upload_factors(const core::LoraPool& pool, std::string& err);
    /// Copies the slot table and per-slot request scales to the device using the host table's current state.
    bool upload_table(const core::ModifierTable& slots, std::string& err);
    /// Host-only observation (no device work): updates `active()` and the host table copy for a window's graph shape.
    void observe(const core::ModifierTable& slots);
    /// Per-slot LoRA request scale (the request's `lora_scale`, default 1.0); updates the host copy and the device word
    /// when the table is resident.  Called between windows, outside any capture.
    bool set_slot_scale(int32_t slot, float scale);
    /// The slot a window that passes no row map reads, copied on `stream` so the copy is ordered with the kernels.
    bool set_uniform_slot(int32_t slot, void* stream) const;
    /// A batch window's `rows` row slots, copied on `stream` into the fixed buffer.
    bool set_row_slots(const int32_t* slots, int rows, void* stream) const;

    bool resident() const { return table_ != nullptr; }
    /// Host-side switch: at least one slot carries a non-zero LoRA request right now.
    bool active() const { return active_; }
    /// The device pointers a model's captured graph reads.
    const core::SlotModifier* table() const { return table_; }
    const float* slot_scale() const { return slot_scale_; }
    const LoraAdapterDev* adapters() const { return adapters_; }
    int32_t adapter_count() const { return n_adapters_; }
    int32_t module_count() const { return module_count_; }
    const int32_t* row_slots() const { return row_slots_; }
    const int32_t* uniform_slot() const { return uniform_slot_; }
    /// Stable global module index for a canonical module name, or -1 before an upload or when no adapter holds it.
    int32_t module_id(const std::string& canonical_name) const;
    /// Bumped whenever a device buffer is (re)allocated or the adapter/module mapping changes: a captured graph then
    /// holds a stale address or stale module ids and must be dropped.
    uint64_t epoch() const { return epoch_; }
    uint64_t generation() const { return generation_; }
    /// Frees every buffer on the device it was allocated on.
    void destroy();

private:
    bool ensure_rows(int rows, std::string& err);
    bool ensure_uniform(std::string& err);
    void refresh_active();

    core::SlotModifier* table_ = nullptr;
    float* slot_scale_ = nullptr;
    LoraAdapterDev* adapters_ = nullptr;
    LoraModuleDev* modules_ = nullptr;
    float* plane_ = nullptr;
    int32_t* row_slots_ = nullptr;
    int32_t* uniform_slot_ = nullptr;
    int32_t* h_uniform_slot_ = nullptr;
    int32_t capacity_ = 0, rows_ = 0, n_adapters_ = 0, n_slots_in_ = 0, module_count_ = 0;
    int32_t modules_capacity_ = 0, adapters_capacity_ = 0;
    uint64_t plane_floats_ = 0;
    int device_ = 0;
    uint64_t generation_ = 0, epoch_ = 0, uploaded_tensor_epoch_ = ~0ull;
    bool active_ = false;

    std::vector<core::SlotModifier> host_table_;
    std::vector<float> host_scales_;
    std::vector<std::string> module_names_;
    std::unordered_map<std::string, int32_t> module_ids_;
    std::vector<LoraModuleDev> host_modules_;
    std::vector<LoraAdapterDev> host_adapters_;
    std::vector<float> host_plane_;
};

/// Low-level SGMV delta: for every row r, y[r] += request_scale[slot] * (alpha / rank) * B (A x[r]) when the row's slot
/// names an adapter holding `module_id` at matching extents.  A base slot, zero scale, or absent module writes nothing
/// (unless `copy_base` copies x to y for a base slot).  One block a row, deterministic
/// fixed-order reduction; supports arbitrary rank (fast path up to 1024 in shared memory, tiled fallback above).
void lora_sgmv_delta(void* y, const void* x, int rows, int in_dim, int out_dim, int64_t x_stride, int64_t y_stride,
                     const core::SlotModifier* table, const float* slot_scale, const LoraAdapterDev* adapters,
                     int32_t n_adapters, int32_t module_count, int32_t module_id, int32_t fixed_slot,
                     const int32_t* slot_of_row, const int32_t* uniform_slot, LoraElem x_type, LoraElem y_type,
                     bool copy_base, void* stream);

/// The same using a LoraMirror's resident table/factors and row-slot buffers (pass `slot_of_row = mirror.row_slots()`
/// for a batch window, or `uniform_slot = mirror.uniform_slot()` for a prompt / solo call).
void lora_sgmv_delta(const LoraMirror& mirror, void* y, const void* x, int rows, int in_dim, int out_dim,
                     int64_t x_stride, int64_t y_stride, int32_t module_id, int32_t fixed_slot,
                     const int32_t* slot_of_row, const int32_t* uniform_slot, LoraElem x_type, LoraElem y_type,
                     bool copy_base, void* stream);

}  // namespace moengine::kernels
