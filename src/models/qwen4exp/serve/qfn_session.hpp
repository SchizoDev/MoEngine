// src/models/qwen4exp/serve/qfn_session.hpp - a Flash-Next slot as a session of the shared engine: its windows on the engine's
// verifier over the slot's own state, its cells and running state, its prompt reads and its drafts.
#pragma once

#include "qfn_engine.hpp"

namespace moengine::models::qwen4exp::serve {

class QfnSession final : public moengine::model::BatchSession {
public:
    QfnSession(QfnEngine& e, int b) : e_(e), b_(b) {}
    int slot() const { return b_; }

    moengine::model::Result decode_window(const moengine::model::DecodeRequest& r) override;
    moengine::model::Result prefill_chunk(const moengine::model::PrefillRequest& r) override;
    void end_prompt() override;
    // Streaming-MoE chunks must reach kStreamAllMinDefault (6144) so the fused MXFP8/NVFP4/int8 tensor-core prefill
    // kernels stay active and each 30+ GiB expert pass + cache refill is amortized across >= 6-8k tokens instead of
    // thrashing every 1024 tokens.
    int prefill_window_rows() const override {
        if (!e_.yieldable_reads()) return 0;
        const int64_t cap = e_.o.prefill_chunk > 0 ? std::min<int64_t>(e_.o.prefill_chunk, e_.sp.chunk()) : e_.sp.chunk();
        if (cap >= 8192) return 8192;
        if (cap >= moengine::prefill::Prefill::kStreamAllMinDefault) return (int) moengine::prefill::Prefill::kStreamAllMinDefault;
        return (int) std::max<int64_t>(1024, (cap / 1024) * 1024);
    }
    int prefill_alone_rows() const override { return 0; }
    int prefill_beside_rows() const override { return 1 << 30; }
    /// A text part read on one card gives way at a chunk boundary, its rows, running state and draft context committed
    /// and the prompt path's buffers back (`QfnEngine::yieldable_reads`).
    bool prefill_yieldable() const override { return e_.yieldable_reads(); }
    moengine::model::Result prepare() override { return {}; }
    int batch_rows() const override;
    int round_rows(int slots) const override;
    bool measured_rounds() const override { return true; }
    moengine::model::Result round_begin(int running) override;
    moengine::model::Result decode_kept(moengine::model::ModelSession* const* sessions, const int* kept, int n) override;
    int max_window() const override;
    int own_window(const float* chance, int n) const override;
    bool copy_drafts() const override { return true; }
    moengine::model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    void set_draft_launch_hook(const std::function<void()>* hook) override { e_.solo_hook_ = hook; }
    moengine::model::Result draft_batch(moengine::model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                                      const int* n, int count) override;
    moengine::model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    moengine::model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    moengine::model::Result copy_logits(int row, float* out) override;
    moengine::model::Result resample_row(int row, const float* bias, int32_t& token) override;
    moengine::model::Result set_logit_bias(const float* bias) override;
    /// The slot's runtime modifier (a steering set and strength, a LoRA adapter): the engine mirrors it to the card before
    /// the slot's next window (qfn_modifiers.cpp).
    moengine::model::Result set_slot_modifier(int32_t slot, const moengine::core::SlotModifier& mod,
                                            moengine::core::ModifierTable& table,
                                            const moengine::core::SteeringBank& steering,
                                            const moengine::core::LoraPool& loras, float lora_scale = 1.0f) override;
    /// Steering runs on the control vector's own residual hooks, so a start may serve a profile on this model.
    bool steer_supported() const override { return true; }
    bool lora_supported() const override { return true; }
    bool window_parts(moengine::core::WindowParts& p) const override { return e_.window_parts(p); }
    bool slot_logit_bias() const override { return e_.turns; }

    // the cells and the running state
    moengine::model::Result kv_back(int64_t positions) override;
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    int64_t kv_bytes() const override;
    uint64_t kv_room_wanted(int64_t positions) override;
    void kv_room_take() override;
    int64_t kv_ceiling() override;
    size_t running_bytes() const override;
    moengine::model::Result running_state(int64_t pos, bool save, moengine::core::RunningState& s) override;
    moengine::model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    int64_t disk_row_cells() const override;
    moengine::model::Result save_cells(std::vector<moengine::core::ConversationKv>& kv, int64_t positions) override;
    moengine::model::Result restore_cells(const std::vector<moengine::core::ConversationKv>& kv, int64_t positions) override;
    moengine::model::Result set_history(const int32_t* tokens, int64_t n) override;

    // pictures
    bool reads_patches() const override;
    moengine::model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                       moengine::model::ImageGrid& grid) override;
    moengine::model::Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override;
    void images_done() override;
    moengine::model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, moengine::model::ImageGrid grid) override;

    // the engine's facts
    moengine::model::Result probe_env(moengine::program::ProbeEnv& env) override;
    moengine::model::Result probe_command(const std::string& line) override { return e_.probe_command(line); }
    moengine::model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    moengine::model::Result set_low_memory_ram(bool low, int64_t& expert_slots, int64_t ram_keep_mib) override;
    moengine::model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;
    uint64_t dense_slab_bytes() const override { return e_.dense_slab_bytes(); }
    uint64_t shed_dense(uint64_t bytes, std::string& err) override { return e_.shed_dense(bytes, err); }
    uint64_t map_dense(uint64_t bytes, std::string& err) override { return e_.map_dense(bytes, err); }
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;

    /// A new request in the slot: its drafter's length rule and draft share start over.
    void reset();

protected:
    const char* batch_name() const override { return "qwen4exp"; }
    int64_t batch_context() const override;
    moengine::model::BatchShared& batch_shared() override;
    cudaStream_t batch_stream() const override;
    bool batch_reserve(const moengine::model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const moengine::model::BatchView&, moengine::model::GraphLru<moengine::core::CapturedGraph>::Key&, std::string&) override {
        return true;
    }
    bool batch_forward(const moengine::model::BatchView& v, std::string& err) override;
    bool batch_captured() const override { return false; }
    void batch_take(const moengine::model::BatchView& v, int i) override;
    const int32_t* batch_draw(const moengine::model::BatchView& v, int i, std::string& err) override;

private:
    friend class QfnEngine;
    QfnEngine& e_;
    const int b_;
    // its segment of the last window: first row, rows, position, whether the drafts were its drafter's, the rows kept
    int r0_ = 0, rows_ = 0, kept_ = 0;
    int64_t pos0_ = 0;
    bool own_ = false;
    // the drafter's side: the draft-length rule, the share of drafts accepted and the windows since it last drafted (who
    // takes a draft chain when not every slot can), the drafts it made and their probabilities
    moengine::core::DraftCumAdapt cum_;
    double acc_ = 0.6;
    int64_t since_draft_ = 0;
    int32_t dr_[moengine::spec::DraftPolicy::kMaxT] = {};
    float dp_[moengine::spec::DraftPolicy::kMaxT] = {};
    int n_dr_ = 0;
    bool solo_now() const { return e_.solo() || solo_win_; }
    bool solo_win_ = false;   ///< the last window ran on the verifier's solo path
    bool reading_ = false;   ///< a prompt read of this slot is open (its parts after the first, end_prompt)
};

}  // namespace moengine::models::qwen4exp::serve
