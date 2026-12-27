// include/moengine/model/forwarding_session.hpp - reusable ModelSession decorator base class.
//
// Deriving wrapper sessions (e.g., vision or VMM decorators) from ForwardingSession ensures every ModelSession hook
// (batched decode, split-pipeline, speculative drafting, logprobs, paged RAM KV, VMM shedding, telemetry, and vision)
// forwards automatically to the wrapped session, unwrapping peer pointers in multi-session calls.
#pragma once

#include "moengine/model/adapter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace moengine::model {

class ForwardingSession : public ModelSession {
public:
    explicit ForwardingSession(std::unique_ptr<ModelSession> inner) : inner_(std::move(inner)) {}

    /// Unwraps one or more nested ForwardingSession wrappers to reach the underlying ModelSession.
    static ModelSession* unwrap(ModelSession* s) {
        while (auto* f = dynamic_cast<ForwardingSession*>(s)) s = f->inner_.get();
        return s;
    }

    Result decode_window(const DecodeRequest& r) override { return inner_->decode_window(r); }
    Result prefill_chunk(const PrefillRequest& r) override { return inner_->prefill_chunk(r); }
    int prefill_window_rows() const override { return inner_->prefill_window_rows(); }
    int prefill_alone_rows() const override { return inner_->prefill_alone_rows(); }
    int prefill_beside_rows() const override { return inner_->prefill_beside_rows(); }
    bool prefill_yieldable() const override { return inner_->prefill_yieldable(); }
    int batch_rows() const override { return inner_->batch_rows(); }
    bool batch_ready() const override { return inner_->batch_ready(); }
    int round_rows(int slots) const override { return inner_->round_rows(slots); }
    bool measured_rounds() const override { return inner_->measured_rounds(); }

    Result decode_batch(ModelSession* const* sessions, const DecodeRequest* reqs, int n) override {
        std::vector<ModelSession*> raw((size_t) std::max(0, n));
        for (int i = 0; i < n; ++i) raw[(size_t) i] = unwrap(sessions[i]);
        return inner_->decode_batch(raw.data(), reqs, n);
    }
    bool split_pipeline_capable() const override { return inner_->split_pipeline_capable(); }
    bool split_pipeline_draft_on_stage1() const override { return inner_->split_pipeline_draft_on_stage1(); }
    Result decode_batch_stage0(ModelSession* const* sessions, const DecodeRequest* reqs, int n) override {
        std::vector<ModelSession*> raw((size_t) std::max(0, n));
        for (int i = 0; i < n; ++i) raw[(size_t) i] = unwrap(sessions[i]);
        return inner_->decode_batch_stage0(raw.data(), reqs, n);
    }
    Result decode_batch_stage1(ModelSession* const* sessions, const DecodeRequest* reqs, int n) override {
        std::vector<ModelSession*> raw((size_t) std::max(0, n));
        for (int i = 0; i < n; ++i) raw[(size_t) i] = unwrap(sessions[i]);
        return inner_->decode_batch_stage1(raw.data(), reqs, n);
    }
    void set_split_pipeline_overlap(bool on) override { inner_->set_split_pipeline_overlap(on); }
    Result round_begin(int running) override { return inner_->round_begin(running); }
    Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override {
        std::vector<ModelSession*> raw((size_t) std::max(0, n));
        for (int i = 0; i < n; ++i) raw[(size_t) i] = unwrap(sessions[i]);
        return inner_->decode_kept(raw.data(), kept, n);
    }

    Result prepare() override { return inner_->prepare(); }
    void end_prompt() override { inner_->end_prompt(); }
    Result set_logit_bias(const float* bias) override { return inner_->set_logit_bias(bias); }
    Result set_slot_modifier(int32_t slot, const core::SlotModifier& mod, core::ModifierTable& table,
                             const core::SteeringBank& steering, const core::LoraPool& loras,
                             float lora_scale = 1.0f) override {
        return inner_->set_slot_modifier(slot, mod, table, steering, loras, lora_scale);
    }
    bool steer_supported() const override { return inner_->steer_supported(); }
    bool lora_supported() const override { return inner_->lora_supported(); }
    bool slot_logit_bias() const override { return inner_->slot_logit_bias(); }
    Result resample_row(int row, const float* bias, int32_t& token) override {
        return inner_->resample_row(row, bias, token);
    }

    int max_window() const override { return inner_->max_window(); }
    int max_verify_window() const override { return inner_->max_verify_window(); }
    bool window_cold() const override { return inner_->window_cold(); }
    bool window_parts(core::WindowParts& parts) const override { return inner_->window_parts(parts); }
    double window_capture_ms() const override { return inner_->window_capture_ms(); }
    int prompt_fold_window() const override { return inner_->prompt_fold_window(); }
    int window_limit(int64_t pos) const override { return inner_->window_limit(pos); }
    int own_window(const float* chance, int n) const override { return inner_->own_window(chance, n); }
    bool copy_drafts() const override { return inner_->copy_drafts(); }
    Result draft_begin(int32_t anchor, int64_t pos, int n) override { return inner_->draft_begin(anchor, pos, n); }
    void set_draft_launch_hook(const std::function<void()>* hook) override { inner_->set_draft_launch_hook(hook); }
    Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                       int count) override {
        std::vector<ModelSession*> raw((size_t) std::max(0, count));
        for (int i = 0; i < count; ++i) raw[(size_t) i] = unwrap(peers[i]);
        return inner_->draft_batch(raw.data(), anchors, pos, n, count);
    }
    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override {
        return inner_->draft_end(ids, conf, max_n, n, need);
    }

    Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        return inner_->row_logprobs(row0, n, picks, top, out);
    }
    Result copy_logits(int row, float* out) override { return inner_->copy_logits(row, out); }

    Result set_low_memory(bool low, int64_t& expert_slots) override {
        return inner_->set_low_memory(low, expert_slots);
    }
    uint64_t dense_slab_bytes() const override { return inner_->dense_slab_bytes(); }
    uint64_t shed_dense(uint64_t bytes, std::string& err) override { return inner_->shed_dense(bytes, err); }
    uint64_t map_dense(uint64_t bytes, std::string& err) override { return inner_->map_dense(bytes, err); }
    bool shed_vision_idle(int64_t idle_s) override { return inner_->shed_vision_idle(idle_s); }
    bool vision_host_resident() const override { return inner_->vision_host_resident(); }
    Result set_low_memory_ram(bool low, int64_t& expert_slots, int64_t ram_keep_mib) override {
        return inner_->set_low_memory_ram(low, expert_slots, ram_keep_mib);
    }
    Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override {
        return inner_->set_vram_reserve(mib, expert_slots);
    }

    size_t running_bytes() const override { return inner_->running_bytes(); }
    Result running_state(int64_t pos, bool save, core::RunningState& s) override {
        return inner_->running_state(pos, save, s);
    }
    Result running_restored(int64_t pos, const uint8_t* head) override { return inner_->running_restored(pos, head); }
    size_t cells_bytes(int64_t positions) const override { return inner_->cells_bytes(positions); }
    Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        return inner_->save_cells(kv, positions);
    }
    Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        return inner_->restore_cells(kv, positions);
    }
    bool supports_vram_only_swap() const override { return inner_->supports_vram_only_swap(); }
    size_t vram_swap_bytes(int64_t positions) const override { return inner_->vram_swap_bytes(positions); }
    Result swap_out_vram_only(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        return inner_->swap_out_vram_only(kv, positions);
    }
    Result swap_in_vram_only(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        return inner_->swap_in_vram_only(kv, positions);
    }
    size_t shareable_block_bytes(int32_t block_tokens) const override {
        return inner_->shareable_block_bytes(block_tokens);
    }
    bool supports_paged_ram_kv() const override { return inner_->supports_paged_ram_kv(); }
    Result save_kv_blocks(int32_t block_tokens, int32_t first_block, int32_t end_block,
                          const std::vector<uint8_t*>& page_ptrs, std::vector<core::ConversationKv>* tail_kv,
                          int64_t total_positions) override {
        return inner_->save_kv_blocks(block_tokens, first_block, end_block, page_ptrs, tail_kv, total_positions);
    }
    Result restore_kv_blocks(int32_t block_tokens, const std::vector<const uint8_t*>& page_ptrs,
                             const std::vector<core::ConversationKv>& tail_kv, int64_t total_positions) override {
        return inner_->restore_kv_blocks(block_tokens, page_ptrs, tail_kv, total_positions);
    }
    Result set_history(const int32_t* tokens, int64_t n) override { return inner_->set_history(tokens, n); }

    Result probe_command(const std::string& line) override { return inner_->probe_command(line); }
    Result probe_env(program::ProbeEnv& env) override { return inner_->probe_env(env); }
    int64_t disk_min_tokens() const override { return inner_->disk_min_tokens(); }
    int64_t disk_row_cells() const override { return inner_->disk_row_cells(); }
    ExpertCounts expert_counts() const override { return inner_->expert_counts(); }
    std::vector<CardExperts> experts_by_card() const override { return inner_->experts_by_card(); }
    double off_card_expert_share() const override { return inner_->off_card_expert_share(); }
    int64_t kv_bytes() const override { return inner_->kv_bytes(); }
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        return inner_->expert_map(total, homes, routed);
    }
    std::string info_words() const override { return inner_->info_words(); }

    Result kv_back(int64_t positions) override { return inner_->kv_back(positions); }
    void kv_trim(int64_t positions) override { inner_->kv_trim(positions); }
    std::string kv_pool_line() const override { return inner_->kv_pool_line(); }
    KvAdmissionInfo kv_admission_info() const override { return inner_->kv_admission_info(); }
    void set_host_kv_budget(uint64_t budget_bytes) override { inner_->set_host_kv_budget(budget_bytes); }
    uint64_t host_kv_bytes() const override { return inner_->host_kv_bytes(); }
    uint64_t kv_room_wanted(int64_t positions) override { return inner_->kv_room_wanted(positions); }
    void kv_room_take() override { inner_->kv_room_take(); }
    int64_t kv_ceiling() override { return inner_->kv_ceiling(); }
    bool kv_above_base() const override { return inner_->kv_above_base(); }
    int64_t trim_kv(int64_t keep) override { return inner_->trim_kv(keep); }

    Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                        ImageGrid& grid) override {
        return inner_->encode_image(data, bytes, rows, n_rows, grid);
    }
    Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override {
        return inner_->encode_patches(patches, w, h, rows);
    }
    bool reads_patches() const override { return inner_->reads_patches(); }
    void images_done() override { inner_->images_done(); }
    Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, ImageGrid grid) override {
        return inner_->prefill_embeddings(rows, n_rows, pos, grid);
    }

protected:
    ModelSession& inner() { return *inner_; }
    const ModelSession& inner() const { return *inner_; }

private:
    std::unique_ptr<ModelSession> inner_;
};

}  // namespace moengine::model
