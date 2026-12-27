// include/moengine/models/qwen4exp/kernels/slot_modifiers.hpp - the per-slot runtime modifier on the device side:
// one small table copied once per batch window, and the two kernels a slot's modifier runs.
//
// A slot's `moengine::core::SlotModifier` (16 bytes: LoRA id, steering id, steering strength, flags) lives in a fixed
// device buffer sized for the batch, and a window uploads the whole buffer in one copy.  A captured graph therefore
// reads whichever slots the window runs and never depends on which of them carry a modifier: a base slot, an
// abliterated one (project-out), a thinking-level one (additive) and a LoRA one run in the same graph, and a window
// of base slots skips both kernels with the host's `any_active()`.
//
// Steering applies to the residual stream after a layer's write, the same place the control vector does:
//
//   project out:  h <- h - alpha (h . r_l) r_l        r_l = the set's unit direction at layer l
//   additive:     h <- h + alpha v_l                  an "un-thinking" / thinking-level direction
//
// The residual is a hyper-connected stack of `hc` streams per token, so the hook is `steer_residual_hc`, grid
// (stream, row) like `cvec_apply`: it reads the row's own slot, applies the pending residual write when the caller's
// write is folded into it (`write`), and then the row's mode.  A window that mixes base, project-out and additive
// slots is one launch, and a row of a stock slot still takes the write.
//
// `steering_active()` is the host-side switch the two graphs are captured in: a serving engine whose table carries no
// steering at all runs graphs with no steering kernel in them, and a table that gains (or loses) its first steering
// slot is a graph invalidation, not a per-launch decision.
//
// The LoRA delta is the pool's low-rank write for one module: y += scale * B A x, where a slot without an adapter
// leaves `y` as it is (the caller copies the base result in first).
#pragma once

#include "moengine/core/slot_modifiers.hpp"
#include "moengine/kernels/lora_sgmv.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::kernels {

/// The device mirror of the batch's per-slot modifiers, the steering bank and the LoRA factors.
class SlotModifierTable {
public:
    explicit SlotModifierTable(int32_t max_slots = 32);
    ~SlotModifierTable();
    SlotModifierTable(const SlotModifierTable&) = delete;
    SlotModifierTable& operator=(const SlotModifierTable&) = delete;

    int32_t capacity() const { return capacity_; }
    /// The table the kernels read: `capacity()` 16-byte records, `slot * sizeof(SlotModifier)` apart.  Null until
    /// `upload` has run on the current device.
    const moengine::core::SlotModifier* device() const;
    /// This device has the mirror (a split device uploads its own: `replicate`).
    bool resident() const;

    /// Copies the host table to the device in one record-per-slot copy; the caller has the streams idle (between
    /// windows).  False with `err` when the table does not fit or the copy fails.
    bool upload(const moengine::core::ModifierTable& host, void* stream, std::string& err);
    /// Copies the steering vectors a slot's steer_id indexes: one table per registered set.
    bool upload_steering(const moengine::core::SteeringBank& bank, void* stream, std::string& err);
    /// Copies the low-rank factors of every adapter the pool attached (id order, so `lora_id` indexes the table):
    /// one flat plane and one module descriptor per factor.  A later pool epoch uploads again.
    bool upload_lora(const moengine::core::LoraPool& pool, void* stream, std::string& err);
    /// Puts the tables on the current device too (a layer split steers on each card): from the host copies, so a
    /// second card needs no second load.
    bool replicate(std::string& err);
    /// A per-slot LoRA strength (the request's `lora_scale`), read by the slot's rows; 1 for a slot that sets none.
    /// It reaches the device here when this device holds the table, else with the window's `upload`.
    bool set_lora_scale(int32_t slot, float scale);
    /// Whether any slot of the observed table carries a non-zero LoRA request (the graphs' LoRA-hook switch).
    bool lora_active() const { return lora_.active(); }
    /// Bumped when the LoRA mirror's buffers moved or its adapter tuple changed (graph invalidation).
    uint64_t lora_epoch() const { return lora_.epoch(); }
    /// Stable global module id for a canonical module name, or -1 when no adapter holds it.
    int32_t lora_module_id(const std::string& canonical_name) const { return lora_.module_id(canonical_name); }
    const LoraMirror& lora_mirror() const { return lora_; }
    LoraMirror& lora_mirror() { return lora_; }

    /// Whether any slot of the uploaded table carries a modifier (a host-side check, no device read).
    bool any_active() const { return any_active_; }
    /// Whether any slot of it steers: a window's graph then has to hold the steering hooks, and one of a table without
    /// steering must not launch them at all.  Like `any_active`, a host-side check.
    bool steering_active() const { return steer_active_; }

    /// Takes the host table's state (the flags above and the host copy `slot_steers` reads) without a device copy: the
    /// serving path calls it before every window, so a table that went back to all-base turns the hooks off again.
    void observe(const moengine::core::ModifierTable& host);
    /// Whether `slot`'s record steers at all (its strength, its flags and its set's mode): what a caller needs before it
    /// decides where a layer's residual write happens (a write folded into the next read must be materialised first).
    bool slot_steers(int32_t slot) const;
    /// The slot whose rows a caller that passes no per-row map steers (a prompt chunk, one request's decode), copied on
    /// `stream` so the copy is ordered with the kernels that read it.  -1: no slot.  The device word is allocated once,
    /// so a captured graph may hold its address.
    bool set_uniform_slot(int32_t slot, void* stream);
    int32_t uniform_slot() const { return uniform_slot_host_; }

private:
    int32_t capacity_ = 0;
    std::vector<moengine::core::SlotModifier> table_;   ///< the host copy the window's upload sends
    bool any_active_ = false;
    bool steer_active_ = false;
    int32_t uniform_slot_host_ = -1;                  ///< the device word's value (see `set_uniform_slot`)
    // the steering bank's vectors (one flat plane, the sets' rows in registration order)
    struct SteeringDev;
    SteeringDev* steering_ = nullptr;
    // the shared CUDA-graph-safe LoRA mirror (table + per-slot scales + factor slabs + module descriptors)
    LoraMirror lora_;
};

/// Layer `layer`'s steering on `rows` residual rows of `hidden_size` floats (`stride` apart), row r belonging to
/// slot `slot_of_row[r]`.  Both modes are fused in one kernel: the per-row descriptor picks project-out, additive or
/// nothing, so any mix of slots runs in one launch.  `rows` 0 or a row whose slot is the base model is untouched.
/// One stream per row: a residual without hyper-connections (`steer_residual_hc` with `hc` 1).
void steer_residual(float* h, int64_t rows, int64_t stride, int64_t hidden_size, int32_t layer,
                    const int32_t* slot_of_row, void* stream);

/// The same hook on a hyper-connected residual stack: `hc` streams of `hidden_size` floats per token row, at
/// `R + t * r_ld + c * hidden_size` - where `cvec_apply` applies the control vector.  Row t belongs to slot
/// `slot_of_row[t]`; a null `slot_of_row` makes every row the table's uniform slot (`set_uniform_slot`), and a table
/// without one steers nothing.
///
/// With `write`, the pending residual write `R += bo * 2 sigmoid(inj / hc)` (the fused read's arithmetic, per stream)
/// is applied FIRST and for EVERY row - a row of a stock slot still takes it - so a caller whose write the next read
/// would otherwise have folded can fold it here and steer in the same launch.  Without `write`, `R` must already hold
/// the layer's output.  Throws when this device holds no modifier table.
void steer_residual_hc(float* R, int64_t rows, int64_t r_ld, int64_t hidden_size, int64_t hc, int32_t layer,
                       const int32_t* slot_of_row, const float* bo, int64_t bo_ld, const float* inj, int64_t inj_ld,
                       bool write, void* stream);

/// Whether the engine's modifier table steers at all (`slot_modifiers().steering_active()`): the state a window's graph
/// is captured in, since a graph that carries no steering kernel cannot be replayed for a steered slot.
bool steering_active();
/// Whether the engine's modifier table carries a non-zero LoRA request (the graph's LoRA-hook switch), and the LoRA
/// mirror's semantic/buffer epoch for graph invalidation when adapters or factors change.
bool lora_active();
uint64_t lora_epoch();

/// The slot's LoRA write for one module over `rows` rows: y[r] += scale[r] * B (A x[r]), where r's slot's adapter is
/// `module`'s owner.  Rows of a slot without that adapter get `y[r] = x[r]` when `copy_base` (the caller's base
/// projection is not needed for them), and are left alone otherwise.  One small launch per row: this is the module
/// seam the fused decode path calls, not a batched GEMM.
void lora_delta(float* y, const float* x, int64_t rows, int64_t in_dim, int64_t out_dim, int64_t y_stride,
                const int32_t* slot_of_row, int32_t module, bool copy_base, void* stream);
/// Typed activation variant for the prompt path (its `mixed_h`/`attn_h` rows are BF16) and any strided projection:
/// adds the slot's low-rank delta to `y` without copying base rows.
void lora_delta_typed(const void* x, void* y, int64_t rows, int64_t in_dim, int64_t out_dim, int64_t x_stride,
                      int64_t y_stride, const int32_t* slot_of_row, int32_t module, LoraElem x_type, LoraElem y_type,
                      void* stream);

/// The slots the one table holds when the engine does not state its slot count.
inline constexpr int32_t kSlotModifierDefaultSlots = 32;

/// The one table the engine's serving path uploads into, and the kernels read.  `slots` sizes it on the first call (the
/// engine's slot count): a decoded graph holds the table's address, so it is sized once and never moves, and a later call
/// takes the size the first one gave it.
SlotModifierTable& slot_modifiers(int32_t slots = kSlotModifierDefaultSlots);
/// Releases the device tables (process exit).
void slot_modifiers_release();

}  // namespace moengine::kernels
