#pragma once

#include "moengine/core/elastic_array.hpp"
#include "moengine/core/elastic_host_array.hpp"
#include "moengine/kernels/sampler.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/model/batch_driver.hpp"
#include "moengine/models/nemochonk/elastic_kv.hpp"
#include "moengine/prefill/moe_mmq.hpp"
#include "models/nemochonk/kernels/dsa_kernels.hpp"
#include "models/nemochonk/kernels/nemochonk_kernels.hpp"
#include "models/nemochonk/model.hpp"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace moengine::models::nemochonk {

class NemochonkCpuPool;

class NemochonkSession final : public model::BatchSession {
public:
    static constexpr int kMaxBatchRows = 16;
    static constexpr int kMaxBatchSegs = 16;

    NemochonkSession(NemochonkModel& model, int64_t max_ctx);
    ~NemochonkSession() override;

    model::Result init(NemochonkSession* shared_owner = nullptr);
    void clear_shared_owner_if(const NemochonkSession* owner) {
        if (shared_owner_ == owner) shared_owner_ = nullptr;
    }

    int batch_rows() const override { return kMaxBatchRows; }
    int prefill_window_rows() const override { return std::min(prefill_cap_, 4096); }
    int prefill_alone_rows() const override { return prefill_cap_; }
    int prefill_beside_rows() const override { return 1 << 30; }
    bool batch_ready() const override;
    bool measured_rounds() const override { return true; }
    double off_card_expert_share() const override {
        const auto& c = model_.expert_cache();
        const auto& m = model_.meta();
        const int64_t total = static_cast<int64_t>(m.total_moe_layers()) * static_cast<int64_t>(m.num_experts);
        if (total <= 0 || c.all_resident()) return 0.0;
        const int64_t resident = std::clamp<int64_t>(c.active_slots(), 0, total);
        return static_cast<double>(total - resident) / static_cast<double>(total);
    }

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const float* bias, int32_t& token) override;
    model::Result set_slot_modifier(int32_t b, const core::SlotModifier& mod, core::ModifierTable& table,
                                    const core::SteeringBank& steering, const core::LoraPool& loras,
                                    float lora_scale) override;
    bool steer_supported() const override { return true; }
    void kv_trim(int64_t positions) override;
    /// Ends the conversation: releases all elastic KV backing and lets the expert cache regrow.
    void reset();
    /// Destroys captured solo/MTP CUDA graphs referencing this session's KV pointers or shared host-KV staging.
    void invalidate_kv_graphs();
    bool slot_logit_bias() const override { return true; }
    int max_window() const override { return model_.spec_window(); }
    model::Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override;
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                              int count) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    int max_draft() const;
    void set_session_index(int i) { sess_idx_ = i; }
    ExpertCounts expert_counts() const override {
        auto& c = model_.expert_cache();
        return {static_cast<int64_t>(c.hits), static_cast<int64_t>(c.hits + c.misses),
                static_cast<int64_t>(c.dma_loads), 0};
    }
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    model::Result set_low_memory_ram(bool low, int64_t& expert_slots, int64_t ram_keep_mib) override;
    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;

    // Conversations: GDP conv/SSM state is the checkpoint's running state; the per-position DSA caches, main and MTP,
    // are its cells. This makes prompt checkpoints, conversation parking and KV-pool preemption work.
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    size_t shareable_block_bytes(int32_t block_tokens) const override;
    bool supports_paged_ram_kv() const override;
    model::Result save_kv_blocks(int32_t block_tokens, int32_t first_block, int32_t end_block,
                                 const std::vector<uint8_t*>& page_ptrs,
                                 std::vector<core::ConversationKv>* tail_kv, int64_t total_positions) override;
    model::Result restore_kv_blocks(int32_t block_tokens, const std::vector<const uint8_t*>& page_ptrs,
                                    const std::vector<core::ConversationKv>& tail_kv,
                                    int64_t total_positions) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    int64_t kv_bytes() const override;
    uint64_t host_kv_bytes() const override;
    bool kv_on_host() const { return kv_on_host_; }
    void set_host_kv_budget(uint64_t budget_bytes) override;
    model::Result kv_back(int64_t positions) override;
    std::string kv_pool_line() const override;
    KvAdmissionInfo kv_admission_info() const override;
    void kv_room_take() override;
    int64_t kv_ceiling() override;
    bool kv_above_base() const override;
    int64_t trim_kv(int64_t keep) override;

protected:
    const char* batch_name() const override { return "nemochonk"; }
    int64_t batch_context() const override { return max_ctx_; }
    model::BatchShared& batch_shared() override { return model_.batch_shared(); }
    cudaStream_t batch_stream() const override { return static_cast<cudaStream_t>(stream_); }
    bool batch_captured() const override { return false; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key,
                     std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string& err) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;

private:
    bool steer_active() const {
        return steer_mod_.steer_id >= 0 && steer_mod_.steer_alpha != 0.0f && steer_table_ != nullptr;
    }
    model::Result run_tokens(const int32_t* tokens, int T, int64_t pos, bool need_logits, bool save_gdp_snaps,
                             const float* emb_rows = nullptr, int tap_lane = -1);
    void capture_dflash2_tap(const BlockWeights& bw, int T, int lane, cudaStream_t cu);
    void settle_dflash2_pending(int kept_n);
    void record_decode_doorbell_body(int T, bool save_gdp_snaps, bool graph_dpos, int64_t eager_pos, int max_keys);
    void record_decode_batch_body(const model::BatchView& v);
    void record_doorbell_hits(int moe_idx, const kernels::NemochonkDoorbellLayer* lay);
    void record_doorbell_miss(int moe_idx, int eid);
    /// Promotes missed experts into VRAM asynchronously; `protect_from_layer` pins the slots of that layer and above
    /// (the layers the window/drafter in flight can still read).
    void flush_pending_promos(int protect_from_layer = 0x7fffffff);
    /// Records the GDP state commit (`full`) or kept-row replay (`k < T`) for `key` rows on this session's stream.
    void record_gdp_replay_body(bool full, int key);
    model::Result run_decode_doorbell(const int32_t* tokens, int T, int64_t pos, bool save_gdp_snaps);
    void run_mtp_step(int d, const float* h_in, int64_t pos, float* h_out);
    void record_mtp_chain_graphed(int steps, int max_keys);
    /// The draft step's head pick through the 2-bit screen when one is built (BF16 and block-MXFP8 heads alike);
    /// false: no screen, the caller runs the verbatim head GEMV and sample/row_logprobs.
    bool mtp_screen_head(const float* h_out, int32_t* out_id, float* out_lp);
    void settle_mtp_pending(int kept_n);
    void mtp_populate_rows(const float* h_rows, const float* h_carry, const int32_t* tokens, int64_t pos0,
                           int n_rows);
    void reset_state();
    int64_t kv_backed_tokens() const;
    model::Result ensure_kv_capacity_res(int64_t need_tokens);
    bool ensure_kv_capacity(int64_t need_tokens);

    bool ensure_prefill_staging(std::string& err);
    void release_prefill_staging();
    const kernels::DsaHostKvStage* ensure_host_kv_staging();
    void release_host_kv_staging();
    uint8_t* dsa_kv_data(int layer) const {
        return kv_on_host_ ? dsa_kv_host_arrays_[static_cast<size_t>(layer)]->data()
                           : dsa_kv_arrays_[static_cast<size_t>(layer)].data();
    }
    uint64_t dsa_kv_backed(int layer) const {
        return kv_on_host_ ? dsa_kv_host_arrays_[static_cast<size_t>(layer)]->backed()
                           : dsa_kv_arrays_[static_cast<size_t>(layer)].backed();
    }
    uint8_t* mtp_kv_data() const {
        return kv_on_host_ ? mtp_kv_host_array_.data() : mtp_kv_array_.data();
    }
    uint64_t mtp_kv_backed() const {
        return kv_on_host_ ? mtp_kv_host_array_.backed() : mtp_kv_array_.backed();
    }
    void plan_dense_rows(int rows);

    enum class PackFmt { None, Decode, Prefill };
    /// Marks `d_wgemm_act_` as holding `w`'s quantized activation rows for `T` decode rows after a fused kernel.
    void mark_packed_act(const DenseMatrix& w, int T) {
        packed_fmt_ = PackFmt::Decode;
        packed_cols_ = w.cols;
        packed_T_ = T;
    }
    bool ensure_packed_act(const float* x, const DenseMatrix& w, int T, bool always);
    void bf16_dense_linear(const float* x, const DenseMatrix& w, float* y, int ld_y, int T);
    bool dense_linear_emit_packed(const DenseMatrix& w, float* y, int ld_y, int T);
    void dense_linear_to(const float* x, const DenseMatrix& w, float* y, int ld_y, int T);
    void dense_linear(const float* x, const DenseMatrix& w, float* y, int T);
    void dense_linear_packed(const float* x, const DenseMatrix& w, float* y, int T);
    void dense_linear2(const float* x, const DenseMatrix& w0, float* y0, int ld0, const DenseMatrix& w1, float* y1,
                       int ld1, int T);
    void dense_linear3(const float* x, const DenseMatrix& w0, float* y0, int ld0, const DenseMatrix& w1, float* y1,
                       int ld1, const DenseMatrix& w2, float* y2, int ld2, int T);
    bool run_moe_mmq_batch(const void* const* d_w1_ptrs, const void* const* d_w2_ptrs, const int32_t* d_bounds,
                           const int32_t* d_tokens, const int32_t* d_slots, int ng, int np, int max_rows,
                           void* stream, std::string& err);
    /// Whether this session has the staged MXFP4 decode expert workspace and T fits it.
    bool use_staged_decode_experts(int T);
    /// Quantize latent_in (Q8_1), plan the on-card experts via d_expert_table (moe_plan) and run native_expert_grouped
    /// into per-(token, slot) rows d_experts_out_ on `stream` (caller zeroes the rows first and combines afterwards).
    void launch_staged_decode_experts(const int32_t* router_ids, const float* latent_in, int T, int moe_idx,
                                      void* stream);

    NemochonkModel& model_;
    int64_t max_ctx_ = 0;
    void* stream_ = nullptr;
    void* copy_stream_ = nullptr;
    void* copy_event_ = nullptr;
    void* moe_stream_ = nullptr;        // dense/mixer runs on stream_; MMQ expert work runs concurrently here
    void* moe_done_event_ = nullptr;    // recorded on moe_stream_, waited by stream_ before the FFN tail
    void* side_stream_ = nullptr;       // high-priority side stream: drafter routed experts beside attention + shared expert
    void* side_fork_ev_ = nullptr;
    void* side_join_ev_ = nullptr;

    // Dense workspaces: q8_1 activation rows for MXFP8 decode/MTP (T < 16), MXFP8 activation planes for prefill
    // (T >= 16, allocated per prefill chunk and released on exit), and the tiny single-matrix prefill plan buffers.
    void* d_wgemm_act_ = nullptr;          // q8_1 blocks [16][max_k / 32 * 36]
    void* d_prefill_act_ = nullptr;        // MXFP8 planes, owned per session while a prefill chunk runs
    size_t d_prefill_act_bytes_ = 0;
    int32_t* d_dense_bounds_ = nullptr;    // [2] {0, rows}
    int32_t* d_dense_blk_ = nullptr;       // [2] plan_blocks output
    int dense_plan_rows_ = 0;
    PackFmt packed_fmt_ = PackFmt::None;
    int packed_cols_ = 0;
    int packed_T_ = 0;

    // Persistent per-conversation state (owned per slot)
    float* gdp_conv_state_ = nullptr;  // [n_gdp, channels, conv_kernel - 1]
    float* gdp_ssm_state_ = nullptr;   // [n_gdp, n_v_heads, v_dim, qk_dim]
    // Per-128 pow2-scaled FP8 E4M3 DSA KV: each layer's unified KV row (528 B) and indexer K row (132 B) virtual
    // ranges are [max_ctx, row bytes], backed as the conversation grows. When concurrent KV growth would push
    // ExpertVramCache below its protection floor, `dsa_kv` (+ `mtp_kv`) spills to demand-committed pinned UVA RAM
    // (`dsa_kv_host_arrays_` / `mtp_kv_host_array_`) while `dsa_idx_k_arrays_` stays in GDDR7 VRAM.
    std::vector<core::ElasticArray> dsa_kv_arrays_;
    std::vector<core::ElasticArray> dsa_idx_k_arrays_;
    std::vector<std::unique_ptr<core::ElasticHostArray>> dsa_kv_host_arrays_;
    bool host_kv_opened_ = false;
    bool kv_on_host_ = false;
    bool owns_shared_ = true;          // Slot 0 owns reusable forward scratch; slots 1..N alias it

    // Shared lazy VRAM staging for host-spilled pinned-UVA DSA KV caches (`kv_on_host_ == true`).
    // Owned by slot 0 (`owns_shared_`) and shared by sibling sessions; allocated only once a slot spills to host KV.
    // Staging per 16-row attention slice bounds unique keys to <= 16 * 2048 = 32768 (zero UVA overflow at any context).
    static constexpr int kHostKvStageCap = 32768;
    static constexpr int kHostKvStageMaxRows = kernels::kDsaSparseMqaSplitMaxT;
    kernels::DsaHostKvStage host_kv_stage_{};
    size_t host_kv_stage_bytes_ = 0;
    uint32_t batch_host_kv_mask_ = 0;

    // Prefill chunking: full chunk up to kMaxChunk = 16384 rows when VRAM allows (amortizes RAM expert reads across
    // larger prompts; prefill_cap_ steps down powers of two on tight VRAM), while dense/mixer/shared scratch is sized
    // for kSubChunk = 512 to keep VRAM overhead tiny.
    static constexpr int kMaxChunk = 16384;
    static constexpr int kMinChunk = 512;
    static constexpr int kSubChunk = 512;
    static constexpr int kDp4aMaxChunk = 64;
    static constexpr int kMmqMaxRows = 8192;
    int prefill_cap_ = kMaxChunk;           // runtime capacity of chunk-wide buffers
    uint16_t* d_emb_bf16_ = nullptr;       // [kSubChunk, dim]
    float* d_emb_f32_ = nullptr;           // [kSubChunk, dim] picture embedding rows
    int32_t* d_emb_tok_ = nullptr;         // [kMaxSpecWindow] token ids for the gather kernel
    float* d_streams_ = nullptr;           // [kMaxChunk, num_residuals, dim]
    float* d_normed_ = nullptr;            // [kSubChunk, dim]
    float* d_shortcut_normed_ = nullptr;   // [kSubChunk, dim]
    float* d_mixer_out_ = nullptr;         // [kSubChunk, dim]
    float* d_ffn_out_ = nullptr;           // [kSubChunk, dim]
    float* d_shared_out_ = nullptr;        // [kSubChunk, dim]
    float* d_gdp_qkv_in_ = nullptr;        // [kSubChunk, q_dim + k_dim + v_dim]
    float* d_gdp_qkv_out_ = nullptr;       // [kSubChunk, q_dim + k_dim + v_dim]
    float* d_gdp_gate_ = nullptr;          // [kSubChunk, out_dim]
    float* d_gdp_decay_ = nullptr;         // [kSubChunk, n_v_heads]
    float* d_gdp_beta_ = nullptr;          // [kSubChunk, n_v_heads * num_hh]
    float* d_gdp_y_ = nullptr;             // [kSubChunk, out_dim]
    float* d_gdp_ynorm_ = nullptr;         // [kSubChunk, out_dim]
    float* d_gdp_prep_ = nullptr;          // [kSubChunk, n_v_heads] shared prep scratch (alpha/beta/q/k_norm)
    float* d_dsa_q_ = nullptr;             // [kSubChunk, n_heads * head_dim]
    float* d_dsa_k_ = nullptr;             // [kSubChunk, head_dim]
    float* d_dsa_v_ = nullptr;             // [kSubChunk, head_dim]
    float* d_dsa_out_ = nullptr;           // [kSubChunk, n_heads * head_dim]
    float* d_idx_q_in_ = nullptr;          // [kSubChunk, dim]
    float* d_idx_q_ = nullptr;             // [kSubChunk, idx_heads * idx_dim]
    float* d_idx_k_ = nullptr;             // [kSubChunk, idx_dim]
    float* d_idx_k_norm_ = nullptr;        // [kSubChunk, idx_dim]
    float* d_idx_w_ = nullptr;             // [kSubChunk, idx_heads]
    float* d_idx_scores_ = nullptr;        // [kSubChunk, max_ctx]
    uint32_t* d_dsa_sel_ = nullptr;        // multi-block top-k scratch (dsa_select_scratch_words())
    float* d_dsa_mqa_scratch_ = nullptr;   // split-K sparse MQA partials
    int32_t* d_topk_idx_ = nullptr;        // [kSubChunk, dsa_topk]
    int* d_topk_cnt_ = nullptr;            // [kSubChunk]
    uint8_t* d_mx_screen_scratch_ = nullptr;  // mx_screen_top1 scratch for MTP drafting (shared)
    uint8_t* d_screen_q8_ = nullptr;          // q8_1 activation for the screen's approximate pass (shared)
    bool screen_fallback_warned_ = false;
    float* d_dense_h_ = nullptr;           // [kSubChunk, max_ff]
    float* d_router_logits_ = nullptr;     // [kSubChunk, num_experts]
    int32_t* d_router_ids_ = nullptr;      // [kMaxChunk, topk]
    float* d_router_w_ = nullptr;          // [kMaxChunk, topk]
    float* d_latent_in_ = nullptr;         // [kMaxChunk, latent_dim]
    float* d_latent_out_ = nullptr;        // [kMaxChunk, latent_dim]
    float* d_latent_cpu_ = nullptr;        // [kMaxChunk, latent_dim] (upload buffer for CPU prefill experts)
    float* d_latent_norm_ = nullptr;       // [kSubChunk, latent_dim]

    // Grouped dp4a MXFP4 GPU buffers (T < kDp4aMaxChunk) + MMQ INT8 tensor-core prefill (T >= kDp4aMaxChunk)
    void* d_x_q8_1_ = nullptr;             // [kDp4aMaxChunk, latent_dim / 32 * 36]
    void* d_h_q8_1_ = nullptr;             // [kDp4aMaxChunk * topk, expert_hidden_dim / 32 * 36]
    const void** d_grp_blobs_ = nullptr;   // [num_experts] (W1 ptrs)
    const void** d_grp_w2_blobs_ = nullptr;// [num_experts] (W2 ptrs for MMQ)
    int32_t* d_grp_offsets_ = nullptr;     // [num_experts + 1]
    int32_t* d_grp_tokens_ = nullptr;      // [kMaxChunk * topk]
    int32_t* d_grp_slots_ = nullptr;       // [kMaxChunk * topk] original (token, slot) pair indices
    float* d_grp_weights_ = nullptr;       // [kMaxChunk * topk]

    // Staged MXFP4 decode routed experts: moe_plan's groups + native_expert_grouped's workspace and per-(token, slot)
    // output rows (max_staged_pairs_ = kMaxSpecWindow * num_experts_per_tok when the model has the staged 768x4096 shape)
    int max_staged_pairs_ = 0;
    unsigned long long* d_exp_plan_ptr_ = nullptr;  // [max_staged_pairs_]
    int32_t* d_exp_plan_start_ = nullptr;           // [max_staged_pairs_ + 2]
    int32_t* d_exp_plan_ng_ = nullptr;              // [1]
    int32_t* d_exp_plan_dst_ = nullptr;             // [max_staged_pairs_]
    int32_t* d_exp_plan_tok_ = nullptr;             // [max_staged_pairs_]
    void* d_exp_scratch_ = nullptr;                 // native_expert_scratch_bytes(L, max_staged_pairs_)
    float* d_experts_out_ = nullptr;                // [max_staged_pairs_, expert_latent_dim]
    float* d_prefill_slots_ = nullptr;              // [prefill_cap_ * topk, expert_latent_dim]

    // MMQ INT8 tensor-core prefill buffers
    std::shared_ptr<moengine::prefill::mmq::Context> mmq_ctx_;
    bool mmq_ok_ = false;
    void* d_mmq_xq_ = nullptr;             // max(mmq::q8_bytes, prefill::mxfp8::act_bytes)(kMmqMaxRows, latent_dim)
    float* d_mmq_h_ = nullptr;             // [kMmqMaxRows, expert_hidden_dim]
    void* d_mmq_hq_ = nullptr;             // max(mmq::q8_bytes, prefill::mxfp8::act_bytes)(kMmqMaxRows, expert_hidden_dim)
    float* d_mmq_out_ = nullptr;           // [kMmqMaxRows, latent_dim]
    int32_t* d_mmq_iota_ = nullptr;        // [kMmqMaxRows]
    int32_t* d_mmq_bounds_ = nullptr;      // [num_experts + 1]
    int32_t* d_mxfp8_blk_ = nullptr;       // [num_experts + 64] W4A8 128-row GEMM block plan
    int32_t* h_mmq_bounds_ = nullptr;      // pinned [num_experts + 1]

    // cuBLAS BF16 Tensor-Core GEMM for prefill (T >= 16) on BF16 sensitive projections
    void* cublas_ = nullptr;
    void* d_cublas_ws_ = nullptr;
    uint16_t* d_bf16_act_ = nullptr;       // [kSubChunk, max(dim, hidden_dim)]
    // fork_moe runs BF16 gate/down on side_stream_ while the DSA idx_wk (also BF16) runs on stream_: keep separate
    // cuBLAS handles/workspaces and activation buffers so the two streams never share mutable BF16 state.
    void* cublas_side_ = nullptr;
    void* d_cublas_ws_side_ = nullptr;
    uint16_t* d_bf16_act_side_ = nullptr;
    bool fork_moe_ok_ = false;
    bool on_side_stream_ = false;

    float* d_logits_ = nullptr;            // [logit_rows_, vocab_size] per-session
    int logit_rows_ = 0;
    int32_t* d_pick_ = nullptr;            // [kMaxSpecWindow] per-session
    int32_t* h_pick_ = nullptr;            // pinned [kMaxSpecWindow] per-session (for batch_draw)
    float* d_batch_logits_ = nullptr;      // shared [kMaxBatchRows, vocab_size]
    float* d_batch_last_hidden_ = nullptr; // shared [kMaxBatchRows, dim]
    int32_t* d_seg_pos_ = nullptr;         // shared [kMaxBatchSegs]
    int32_t* h_seg_pos_ = nullptr;         // shared pinned [kMaxBatchSegs]

    // Shared batch pointer tables (fixed device addresses + pinned host mirror) for session-agnostic batch graphs.
    // One contiguous staging block per side is uploaded with a single async H2D copy in batch_stage().
    void* batch_ptr_tables_dev_ = nullptr;
    void* batch_ptr_tables_host_ = nullptr;
    size_t batch_ptr_tables_bytes_ = 0;
    float** d_gdp_conv_state_ptrs_ = nullptr;  // [n_gdp * kMaxBatchSegs]
    float** d_gdp_ssm_state_ptrs_ = nullptr;   // [n_gdp * kMaxBatchSegs]
    float** d_gdp_rec_in_ptrs_ = nullptr;      // [n_gdp * kMaxBatchSegs]
    float** d_gdp_rec_decay_ptrs_ = nullptr;   // [n_gdp * kMaxBatchSegs]
    float** d_gdp_rec_beta_ptrs_ = nullptr;    // [n_gdp * kMaxBatchSegs]
    uint8_t** d_dsa_idx_k_ptrs_ = nullptr;     // [n_dsa * kMaxBatchSegs]
    uint8_t** d_dsa_kv_ptrs_ = nullptr;        // [n_dsa * kMaxBatchSegs]
    int32_t* d_batch_row0_ = nullptr;          // [kMaxBatchSegs + 1]
    uint8_t* d_batch_keep_ssm_ = nullptr;      // [kMaxBatchSegs]
    uint8_t** d_mtp_idx_k_ptrs_ = nullptr;     // [kMaxMtpDrafts * kMaxBatchSegs]
    uint8_t** d_mtp_kv_ptrs_ = nullptr;        // [kMaxMtpDrafts * kMaxBatchSegs]
    int32_t* d_mtp_seg_pos_ = nullptr;         // [kMaxMtpDrafts * kMaxBatchSegs]
    int32_t* d_mtp_row0_ = nullptr;            // [kMaxMtpDrafts * (kMaxBatchSegs + 1)]
    float** h_gdp_conv_state_ptrs_ = nullptr;  // pinned mirrors of the tables above
    float** h_gdp_ssm_state_ptrs_ = nullptr;
    float** h_gdp_rec_in_ptrs_ = nullptr;
    float** h_gdp_rec_decay_ptrs_ = nullptr;
    float** h_gdp_rec_beta_ptrs_ = nullptr;
    uint8_t** h_dsa_idx_k_ptrs_ = nullptr;
    uint8_t** h_dsa_kv_ptrs_ = nullptr;
    int32_t* h_batch_row0_ = nullptr;
    uint8_t* h_batch_keep_ssm_ = nullptr;
    uint8_t** h_mtp_idx_k_ptrs_ = nullptr;
    uint8_t** h_mtp_kv_ptrs_ = nullptr;
    int32_t* h_mtp_seg_pos_ = nullptr;
    int32_t* h_mtp_row0_ = nullptr;
    float* d_bias_ = nullptr;              // [vocab_size] device upload for set_logit_bias
    float* d_mask_ = nullptr;              // [vocab_size] device upload for resample_row grammar mask
    bool has_bias_ = false;
    moengine::kernels::SamplerParams last_sampling_{};
    uint64_t redraw_counter_ = 0;
    int32_t* d_history_ = nullptr;
    int history_cap_ = 0;

    // Pinned host staging for zero-stall async H2D/D2H transfers
    int32_t* h_router_ids_ = nullptr;
    float* h_router_w_ = nullptr;
    const void** h_grp_blobs_ = nullptr;
    const void** h_grp_w2_blobs_ = nullptr;
    int32_t* h_grp_offsets_ = nullptr;
    int32_t* h_grp_tokens_ = nullptr;
    int32_t* h_grp_slots_ = nullptr;
    float* h_grp_weights_ = nullptr;
    float* h_latent_in_ = nullptr;
    float* h_cpu_latent_ = nullptr;
    uint16_t* h_emb_stage_[2] = {nullptr, nullptr};  // pinned [kSubChunk, dim] double buffer for prefill uploads
    void* emb_stage_ev_[2] = {nullptr, nullptr};
    int32_t* h_emb_tok_ = nullptr;                   // pinned [kMaxSpecWindow] token ids for small-T gather

    // Reusable host routing scratch (no per-call allocations)
    std::vector<int> exp_counts_;
    std::vector<int> exp_pos_;
    std::vector<int32_t> sorted_tok_;
    std::vector<int32_t> sorted_slot_;
    std::vector<float> sorted_w_;

    // Double-buffered PCIe streaming ring for prefill RAM-resident MXFP4 experts (32 slots = ~107 MiB, no cache eviction)
    static constexpr int kRingBatchSize = 16;
    uint8_t* d_stream_ring_ = nullptr;         // [2 * kRingBatchSize * expert_blob_bytes]
    void* ring_copy_ev_[2] = {nullptr, nullptr};
    void* ring_comp_ev_[2] = {nullptr, nullptr};
    const void** d_ring_blobs_[2] = {nullptr, nullptr};
    const void** d_ring_w2_blobs_[2] = {nullptr, nullptr};
    int32_t* d_ring_offsets_[2] = {nullptr, nullptr};
    int32_t* d_ring_tokens_[2] = {nullptr, nullptr};
    int32_t* d_ring_slots_[2] = {nullptr, nullptr};
    float* d_ring_weights_[2] = {nullptr, nullptr};
    const void** h_ring_blobs_[2] = {nullptr, nullptr};
    const void** h_ring_w2_blobs_[2] = {nullptr, nullptr};
    int32_t* h_ring_offsets_[2] = {nullptr, nullptr};
    int32_t* h_ring_tokens_[2] = {nullptr, nullptr};
    int32_t* h_ring_slots_[2] = {nullptr, nullptr};
    float* h_ring_weights_[2] = {nullptr, nullptr};

    // Persistent multi-core AVX-VNNI/AVX2 CPU pool for overlapped RAM-expert compute
    std::shared_ptr<NemochonkCpuPool> cpu_pool_;

    int last_T_ = 0;
    bool last_save_snaps_ = false;
    bool last_batch_replay_ = false;
    NemochonkSession* shared_owner_ = nullptr;
    NemochonkSession* gdp_ssm_win_owner_ = nullptr;
    int64_t last_win_pos_ = -1;
    int64_t cur_pos_ = 0;          // positions processed so far (state is valid at this position)
    int64_t last_window_pos_ = -1; // pos of the last decode_window call, for decode_kept rewinds
    // Rows at or past this position in the MTP caches may hold stale data from another conversation/prefix; zero them
    // before the next draft reads them.
    int64_t mtp_dirty_from_ = 0;
    int sess_idx_ = 0;                 // DFlash 2 ring set index for this session
    float* d_tap_tmp_ = nullptr;       // [kTapRows, dim] shared block-readout tap temp
    int32_t* d_lp_picks_ = nullptr;    // per-session lazy scratch for row_logprobs()
    float* d_lp_out_ = nullptr;
    float* d_lp_scr_ = nullptr;
    size_t lp_cap_rows_ = 0;
    int dflash2_pending_T_ = 0;        // lane-0 tap rows waiting for decode_kept
    int dflash2_pending_row0_ = 0;
    int64_t dflash2_pending_pos_ = 0;
    int32_t* d_df_draft_ids_ = nullptr;    // [kMaxSpecWindow] device draft tokens (speculative sampling)
    int32_t* d_df_q_ids_ = nullptr;        // [kMaxSpecWindow * top_k] device proposal ids
    float* d_df_q_p_ = nullptr;            // [kMaxSpecWindow * top_k] device proposal probs
    bool dflash2_stored_ = false;          // batch draft_batch copied this session's drafts

    // MTP speculative decoding state & GDP kept-row replay (per-token raw conv inputs/decay-beta + window SSM state)
    static constexpr int kMaxSpecWindow = 16;
    static constexpr int kMaxMtpDrafts = 3;      // MTP chain depth, decoupled from --spec window size
    float draft_conf_[kMaxSpecWindow] = {};
    static constexpr int kDecodeCtxBuckets = moengine::models::nemochonk::kDecodeCtxBuckets;
    float* gdp_rec_in_ = nullptr;      // [n_gdp][kMaxSpecWindow][gdp_ch] raw conv inputs of the pending window
    float* gdp_rec_decay_ = nullptr;   // [n_gdp][kMaxSpecWindow][n_v_heads] raw decay inputs
    float* gdp_rec_beta_ = nullptr;    // [n_gdp][kMaxSpecWindow][n_v_heads * n_hh] raw beta inputs
    float* gdp_ssm_win_ = nullptr;     // [n_gdp][n_v_heads][v_dim][qk_dim] window final SSM state
    float* d_last_hidden_ = nullptr;
    core::ElasticArray mtp_kv_array_;     // BF16/FP8 K+V [max_ctx, row bytes]
    core::ElasticHostArray mtp_kv_host_array_;  // pinned UVA host mirror when kv_on_host_ is active
    core::ElasticArray mtp_idx_k_array_;  // scaled FP8 [max_ctx, 132 B]
    float* d_mtp_cat_ = nullptr;
    float* d_mtp_x_ = nullptr;
    float* d_mtp_res_ = nullptr;
    float* d_mtp_h_in_ = nullptr;
    float* d_mtp_h_a_ = nullptr;
    float* d_mtp_h_b_ = nullptr;
    float* d_mtp_prompt_cat_ = nullptr;
    float* d_pre_norm_h_ = nullptr;
    float* d_mtp_h_carry_ = nullptr;
    bool mtp_h_carry_valid_ = false;
    int32_t last_win_tokens_[kMaxSpecWindow] = {};
    int mtp_pending_T_ = 0;
    int32_t* d_draft_ids_ = nullptr;
    int32_t* d_mtp_pos_ = nullptr;
    int32_t* h_mtp_pos_ = nullptr;
    float* d_draft_lp_ = nullptr;
    float* d_draft_lp_scr_ = nullptr;
    float* h_draft_lp_ = nullptr;
    int32_t draft_ids_[kMaxSpecWindow] = {};
    int draft_n_ = 0;
    void* mtp_graphs_[kMaxSpecWindow][kDecodeCtxBuckets] = {};  // cudaGraphExec_t per (steps, ctx_bucket)
    bool mtp_graph_failed_[kMaxSpecWindow][kDecodeCtxBuckets] = {};

    // Device-side expert table + mapped pinned doorbell + CUDA Graph decode fast path
    kernels::NemochonkDoorbell* h_doorbell_ = nullptr;
    kernels::NemochonkDoorbell* d_doorbell_ = nullptr;
    int32_t* d_hit_ng_ = nullptr;
    uint32_t* d_win_id_ = nullptr;
    int32_t* d_pos_ = nullptr;
    uint32_t* h_win_id_ = nullptr;
    int32_t* h_pos_ = nullptr;
    void* decode_graphs_[kMaxSpecWindow + 1][2][kDecodeCtxBuckets] = {};  // cudaGraphExec_t per (T, snap, ctx_bucket)
    bool graph_capture_failed_[kMaxSpecWindow + 1][2][kDecodeCtxBuckets] = {};
    // GDP kept-row replay graphs: index 0 keys the partial replay by the kept row count, index 1 the full-commit
    // convolution/SSM state commit by the window width (both `1..kMaxSpecWindow`).
    void* gdp_replay_graphs_[2][kMaxSpecWindow + 1] = {};
    bool gdp_replay_failed_[2][kMaxSpecWindow + 1] = {};

    // Per-slot runtime steering (abliteration / thinking level) for this session's windows.
    core::SlotModifier steer_mod_{};
    const SteeringGpuTable* steer_table_ = nullptr;

    // Leader-side state staged by batch_stage for batch_forward.
    model::GraphLru<core::CapturedGraph>::Key batch_graph_key_;
    uint32_t batch_win_seq_ = 0;
    int batch_seg_buckets_[kMaxBatchSegs] = {};
    bool batch_seg_save_snaps_[kMaxBatchSegs] = {};
};

}  // namespace moengine::models::nemochonk
