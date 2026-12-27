// src/models/qwen4exp/serve/qfn_modifiers.cpp - a slot's runtime modifier: the steering set and strength and the LoRA
// adapter it names, mirrored onto the card between windows so no captured graph ever has to be re-recorded for it.
//
// The steering mirror is one table sized to the engine's slots (kernels::slot_modifiers); the LoRA factors live in the
// shared CUDA-graph-safe kernels::LoraMirror.  A window of stock slots never touches either - `ModifierTable::
// has_any_active()` is false, nothing is uploaded, and the graph that runs carries no modifier kernel at all.  Whether
// ANY slot steers and whether ANY slot carries LoRA decide the shape of the window graphs, so `sync_modifiers` observes
// the table before every window and a table that changed either state drops every captured window graph.
#include "qfn_session.hpp"

namespace moengine::models::qwen4exp::serve {

using moengine::model::Result;
using moengine::model::Status;

namespace core = moengine::core;

// A slot's binding: validated against the banks, its adapter pinned in the pool, and the table marked for the next
// window's upload.  Both steering and LoRA run on the per-slot modifiers this engine mirrors to every card.
Result QfnEngine::set_slot_modifier(int32_t b, const core::SlotModifier& mod, core::ModifierTable& table,
                                    const core::SteeringBank& steering, const core::LoraPool& loras, float lora_scale) {
    mod_table_ = &table;
    mod_steering_ = &steering;
    mod_loras_ = &loras;
    if (b < 0 || b >= (int32_t) table.capacity()) return {Status::Error, "a modifier of a slot this engine does not have"};
    if (mod.steer_id >= 0 && steering.get(mod.steer_id) == nullptr)
        return {Status::Error, "the steering set this slot names is not loaded"};
    if (mod.lora_id >= 0 && loras.tensors(mod.lora_id) == nullptr)
        return {Status::Error, "the LoRA adapter this slot names holds no factors"};
    auto& dev = moengine::kernels::slot_modifiers(table.capacity());
    if (!dev.set_lora_scale(b, lora_scale)) return {Status::Error, "the slot's LoRA scale did not reach the card"};
    return {};
}

// Before a window or a prompt read: the banks' vectors (again whenever a set or adapter changed), the table when a
// slot's entry changed, on every card this engine composes residuals on.  The upload runs with the streams idle,
// outside any capture (a capture holds the mirror's address, so the buffer is allocated once and never moves).
bool QfnEngine::sync_modifiers(std::string& e) {
    if (mod_table_ == nullptr) return true;
    auto& dev = moengine::kernels::slot_modifiers(mod_table_->capacity());
    // the host-side state the graphs are recorded against (no device work): a table back to all-base turns the hooks off
    dev.observe(*mod_table_);
    bool uploaded = true;
    // upload only when some slot is active; a stock table reads nothing and the stock graph has no modifier kernels
    if (dev.any_active() && mod_steering_ != nullptr && mod_loras_ != nullptr) {
        const int32_t n_sets = (int32_t) mod_steering_->count();
        const uint64_t epoch = mod_loras_->tensor_epoch();
        const bool banks = !mod_uploaded_ || n_sets != mod_steer_sets_ || epoch != mod_lora_epoch_;
        const bool table = banks || mod_table_->dirty();
        std::vector<int> devices{0};
        for (const auto& st : stages) devices.push_back(st->dev);
        for (const auto& st : pstages) devices.push_back(st->dev);
        int prev = 0;
        if (cudaGetDevice(&prev) != cudaSuccess) prev = 0;
        for (int d : devices) {
            if (d < 0) d = 0;
            if (cudaSetDevice(d) != cudaSuccess) { (void) cudaGetLastError(); continue; }   // a card this box does not have
            if (banks || !dev.resident()) {
                if (!dev.upload_steering(*mod_steering_, nullptr, e) || !dev.upload_lora(*mod_loras_, nullptr, e) ||
                    !dev.upload(*mod_table_, nullptr, e)) {
                    uploaded = false;
                    break;
                }
            } else if (table && !dev.upload(*mod_table_, nullptr, e)) {
                uploaded = false;
                break;
            }
        }
        if (cudaSetDevice(prev) != cudaSuccess) (void) cudaGetLastError();
        if (!uploaded) return false;
        mod_uploaded_ = true;
        mod_steer_sets_ = n_sets;
        mod_lora_epoch_ = epoch;
        mod_table_->mark_uploaded();
    }
    const bool steer = dev.steering_active();
    const bool lora = dev.lora_active();
    const uint64_t lora_ep = dev.lora_epoch();
    if (n_stages > 0) {
        for (int st = 0; st < n_stages; ++st) {
            stage_ver(st).set_steering_active(steer);
            stage_ver(st).set_lora_active(lora, lora_ep);
            if (pipe_on) {
                stage_verb(st).set_steering_active(steer);
                stage_verb(st).set_lora_active(lora, lora_ep);
            }
        }
    } else {
        ver.set_steering_active(steer);
        ver.set_lora_active(lora, lora_ep);
    }
    return true;
}

}  // namespace moengine::models::qwen4exp::serve
