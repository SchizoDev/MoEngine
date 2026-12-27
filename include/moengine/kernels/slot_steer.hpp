// include/moengine/kernels/slot_steer.hpp - a slot's runtime steering (abliteration / thinking level) on a one-stream fp32
// residual, and the device mirror of the server's per-slot table and of the SteeringBank's sets.
//
// A model whose residual is one row of `hidden` fp32 values per token steers it where the layer writes it: project out
// (`h' = h - alpha (h . v) v`, the abliteration direction) or add (`h' = h + alpha v`, a thinking-level direction).  The
// row's slot is read on the card, so one launch runs any mix of base, abliterated and additive rows and a live modifier
// never costs a recapture; a window whose slots are all base launches nothing at all.
//
// The mirror is what makes that graph-safe: every buffer is allocated once and never moves, so a captured graph holds the
// same addresses a base window's does.  What changes the shape of a graph is whether ANY slot steers: a model observes the
// table before every window and drops the graphs it captured in the other state.
#pragma once

#include "moengine/core/slot_modifiers.hpp"

#include <cstdint>
#include <string>

namespace moengine::kernels {

/// One steering set on the device: its [n_layers, n_streams, n_points, hidden] vectors and the mode it runs in.
struct SteerSetDev {
    const float* vectors = nullptr;
    int32_t n_layers = 0, n_streams = 1, n_points = 1, hidden = 0;
    uint32_t mode = 0;   ///< `moengine::core::kSteerProjectOut` / `kSteerAdditive`
};

/// The next step's input that a model folds into its end-of-layer write, for a row this call steered: its own kernel
/// already normed the residual the write produced, so the steered row takes that norm again (`rms(x) * next_w`, as the
/// kernel that wrote it would have).  A row this call does not steer keeps that kernel's bits, untouched.
struct SteerRenorm {
    const float* next_w = nullptr;   ///< [hidden]: the next step's norm weight; null: the residual is steered and nothing else
    void* act = nullptr;             ///< the next step's input as bf16 rows [rows][hidden] (window_gemm.hpp's activations)
    float* xn = nullptr;             ///< the same as fp32 rows [rows][hidden]
    float eps = 0.0f;
};

/// The server's per-slot modifier table and the SteeringBank's sets on the current device.  One per card a model steers
/// on; `upload` runs with the streams idle (between windows, outside any capture).
class SteerMirror {
public:
    SteerMirror() = default;
    ~SteerMirror() { destroy(); }
    SteerMirror(const SteerMirror&) = delete;
    SteerMirror& operator=(const SteerMirror&) = delete;

    /// Copies the table and the bank's sets onto the current device, sized for a window of at most `rows` rows and
    /// `slots.capacity()` slots.  False with `err` when a slot names a set the bank does not hold, or an allocation or a
    /// copy fails.
    bool upload(const core::ModifierTable& slots, const core::SteeringBank& bank, int rows, std::string& err);
    /// The slot a window that passes no row map steers with, copied on `stream` so the copy is ordered with the kernels
    /// that read it (-1: no slot, every row untouched).  The device word is allocated once, so a captured graph may hold
    /// its address.
    bool set_uniform_slot(int32_t slot, void* stream) const;
    /// A batch window's `rows` row slots, copied on `stream` into the fixed buffer the window's graphs hold.
    bool set_row_slots(const int32_t* slots, int rows, void* stream) const;

    bool resident() const { return table_ != nullptr; }
    const core::SlotModifier* table() const { return table_; }
    const SteerSetDev* sets() const { return sets_; }
    /// The window's per-row slots (`slot_of_row` of `steer_residual_rows`): -1 skips a row bucket's padding row.
    const int32_t* row_slots() const { return row_slots_; }
    const int32_t* uniform_slot() const { return uniform_slot_; }
    /// Bumped when a buffer was (re)allocated: a captured graph then holds a stale address and goes.
    uint64_t generation() const { return generation_; }
    /// Frees every buffer, on the device they were allocated on.
    void destroy();

private:
    core::SlotModifier* table_ = nullptr;
    SteerSetDev* sets_ = nullptr;
    float* plane_ = nullptr;
    int32_t* row_slots_ = nullptr;
    int32_t* uniform_slot_ = nullptr;
    int32_t* h_uniform_slot_ = nullptr;   ///< pinned staging for the async uniform slot copy
    int capacity_ = 0, n_sets_ = 0, rows_ = 0, device_ = 0;
    uint64_t floats_ = 0, generation_ = 0;
};

/// Layer `layer`'s steering on `rows` rows of a one-stream fp32 residual, `hidden` values a row, `stride` apart:
///
///   project:  x <- x - alpha (x . v) v      (v a unit direction; x is untouched where v is zero)
///   additive: x <- x + alpha v
///
/// Both modes are fused in one kernel, and the per-row descriptor picks one, so any mix of slots is one launch.  A row's
/// slot is `slot` when that is >= 0 (a call that is one request's and is never captured), else `slot_of_row[t]`, else
/// `*uniform_slot`; a slot of -1 (a row bucket's padding row), a base slot and a slot whose set does not cover this layer
/// are left untouched, bit for bit.
///
/// `point` is the residual hook the caller is at: 0 the layer's post-attention write, 1 its post-FFN write.  A set with
/// two holds a direction per point; one with a single point applies at point 1 only (the end of the layer), whatever hook
/// it is called from, so a caller at both hooks steers a single-point set once.  `renorm` (optional) redos the next step's
/// norm for the rows this call steered.  The CPU reference is `core::SteeringBank::apply_point_f32`.
void steer_residual_rows(float* x, int rows, int64_t stride, int hidden, int32_t layer, int32_t point, int32_t slot,
                         const core::SlotModifier* table, const SteerSetDev* sets, const int32_t* slot_of_row,
                         const int32_t* uniform_slot, const SteerRenorm& renorm, void* stream);

}  // namespace moengine::kernels
