// src/models/inkling2/session.hpp - Inkling 2 Mini ModelSession (BatchSession, 48-visit looped AttnRes,
// elastic full-context KV up to 1M tokens, hybrid VRAM+CPU NVFP4/MXFP8 MoE, RAM-only conversation caching).
// Authored by Gemini (Antigravity).
#pragma once

#include "moengine/core/elastic_array.hpp"
#include "moengine/kernels/cpu/pool.hpp"
#include "moengine/kernels/sampler.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/model/batch_driver.hpp"
#include "models/inkling2/model.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace moengine::models::inkling2 {

struct InklingMoeScratch;
class InklingCpuDoorbell;

class InklingSession final : public model::BatchSession {
public:
    static constexpr int kMaxBatchRows = 16;
    static constexpr int kMaxChunk = 4096;
    static constexpr int kSubChunk = 4096;
    static constexpr int kBaseScratch = 64;
    static constexpr int kTightScratch = kMaxBatchRows;
    static constexpr int kDsparkCtxChunk = 256;

    InklingSession(InklingModel& model, int64_t max_ctx);
    ~InklingSession() override;

    model::Result init(InklingSession* shared_owner = nullptr);
    void drain_stream();
    void invalidate_decode_graphs();

    int batch_rows() const override { return kMaxBatchRows; }
    bool batch_ready() const override { return true; }
    int max_window() const override { return model_.dspark_enabled() ? model_.spec_window() : 1; }
    bool slot_logit_bias() const override { return true; }

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override;
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                              int count) override;
    void set_draft_launch_hook(const std::function<void()>* hook) override { draft_launch_hook_ = hook; }
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    void images_done() override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const float* bias, int32_t& token) override;

    void kv_trim(int64_t positions) override;
    int64_t kv_bytes() const override;
    KvAdmissionInfo kv_admission_info() const override;
    int64_t kv_ceiling() override;

    ExpertCounts expert_counts() const override {
        const auto& c4 = model_.nvfp4_cache();
        const auto& c8 = model_.mxfp8_cache();
        const int64_t hits = static_cast<int64_t>(c4.hits + c8.hits);
        const int64_t total = static_cast<int64_t>(c4.hits + c4.misses + c8.hits + c8.misses);
        const int64_t fetched = static_cast<int64_t>(c4.fetched + c8.fetched);
        return {hits, total, fetched, 0};
    }
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;

    // Conversation parking / checkpointing (RAM only; zero default SSD writes).
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;

protected:
    const char* batch_name() const override { return "inkling2"; }
    int64_t batch_context() const override { return max_ctx_; }
    model::BatchShared& batch_shared() override { return model_.batch_shared(); }
    cudaStream_t batch_stream() const override { return static_cast<cudaStream_t>(stream_); }
    bool batch_captured() const override;
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key,
                     std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string& err) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;

private:
    struct SegSpec {
        InklingSession* session = nullptr;
        const int32_t* tokens = nullptr;
        int n_tokens = 0;
        int64_t pos = 0;
        const float* emb_rows = nullptr;
    };

    model::Result ensure_kv_capacity(int64_t need_tokens);
    int chunk_cap() const { return shared_owner_ ? shared_owner_->scratch_cap_ : scratch_cap_; }
    bool alloc_shared_scratch(int T);
    void free_shared_scratch();
    void propagate_shared_from(const InklingSession* owner);
    bool ensure_shared_scratch(int T);
    void reset_conv_rings();
    void ensure_doorbell();

    void bf16_linear(const float* x, const Bf16Matrix& w, float* y, int T);
    void bf16_linear_tc(const float* x, const Bf16Matrix& w, float* y, int T);
    void run_moe_layer(const LayerWeights& lw, const float* x_f32, float* out_f32, int T, bool is_prefill);
    void dspark_commit_taps(int row0, int count, int64_t pos0);
    void launch_draft_body(int W, int Q);
    model::Result stage_forward_inputs(const std::vector<SegSpec>& segs, int total_T, int& out_max_splits);
    void launch_forward_body(const std::vector<SegSpec>& segs, int total_T, int max_splits_launch,
                             bool compute_logits, int head_row0, int head_n, bool is_prefill);
    model::Result run_forward(const std::vector<SegSpec>& segs, bool compute_logits, int head_row0, int head_n,
                              bool is_prefill);

    InklingModel& model_;
    int64_t max_ctx_ = 1048576;
    int64_t kv_backed_tokens_ = 0;
    int swa_ring_size_ = 0;  ///< sliding_window_size + kSubChunk (never sliding_window_size alone!)

    void* stream_ = nullptr;
    void* cublas_ = nullptr;
    void* d2h_ev_ = nullptr;
    std::string cuda_err_;

    // Per-session full-attention KV caches ([n_full_visits], demand-paged ElasticArray)
    std::vector<std::unique_ptr<core::ElasticArray>> full_k_;
    std::vector<std::unique_ptr<core::ElasticArray>> full_v_;

    // Per-session fixed SWA KV rings ([n_swa_visits], size = swa_ring_size_ * H_kv * D * elem_bytes)
    void* swa_kv_arena_ = nullptr;
    size_t swa_kv_bytes_ = 0;
    std::vector<void*> swa_k_;
    std::vector<void*> swa_v_;

    // Per-session SConv rings ([num_visits] for K, V, attn_out, mlp_out; BF16)
    void* conv_ring_arena_ = nullptr;
    size_t conv_ring_bytes_ = 0;
    std::vector<uint16_t*> k_rings_;
    std::vector<uint16_t*> v_rings_;
    std::vector<uint16_t*> a_rings_;
    std::vector<uint16_t*> m_rings_;

    // Sampling & per-session logits bookkeeping
    int logit_row_base_ = 0;
    int last_logits_rows_ = 0;
    float* d_logit_bias_ = nullptr;
    bool has_logit_bias_ = false;
    int32_t* d_history_ = nullptr;
    size_t history_cap_ = 0;
    float* d_lp_scratch_ = nullptr;
    size_t lp_scratch_floats_ = 0;
    int32_t* d_lp_picks_ = nullptr;
    float* d_lp_out_ = nullptr;
    int lp_cap_rows_ = 0;
    int32_t* d_sample_out_ = nullptr;
    int32_t* h_sample_out_ = nullptr;

    // Decode CUDA graphs (c=1) and staged batch state (for BatchSession captured graphs)
    model::GraphLru<core::CapturedGraph> decode_graphs_{32};
    model::GraphLru<uint8_t> decode_seen_{64};
    model::GraphLru<core::CapturedGraph> draft_graphs_{16};
    model::GraphLru<uint8_t> draft_seen_{32};
    std::vector<SegSpec> batch_segs_;
    int batch_total_T_ = 0;
    int batch_max_splits_ = 0;

    // Shared scratch buffers (owned by slot 0)
    InklingSession* shared_owner_ = nullptr;
    std::vector<InklingSession*> shared_siblings_;
    int scratch_cap_ = 0;
    void* d_scratch_ = nullptr;
    size_t d_scratch_bytes_ = 0;

    int32_t* d_tokens_ = nullptr;
    int32_t* d_pos_ = nullptr;
    int32_t* h_tokens_ = nullptr;
    int32_t* h_pos_ = nullptr;

    // AttnRes stack [max_blocks + 1], prelude_partial, message bank [2], temp attn_out (all BF16 [T, D])
    uint16_t* d_stack_bf16_[8] = {};
    uint16_t* d_prelude_bf16_ = nullptr;
    uint16_t* d_bank_bf16_[2] = {};
    uint16_t* d_attn_out_bf16_ = nullptr;
    uint16_t* d_sub_in_bf16_ = nullptr;    ///< [3, T, D]
    float* d_sub_in_f32_ = nullptr;        ///< [3, T, D]
    float* d_prelude_dest_f32_ = nullptr;  ///< [3, T, D]
    float* d_messages_f32_ = nullptr;      ///< [4, T, D]
    float* d_ctrl_pair_f32_ = nullptr;     ///< [3, T, 2*D]
    float* d_ctrl_hid_f32_ = nullptr;      ///< [3, T, gate_rank]
    float* d_ctrl_gf_f32_ = nullptr;       ///< [3, T, 2*D]
    float* d_yq_ = nullptr;                ///< [T, 6552]
    float* d_yk_ = nullptr;                ///< [T, 1024]
    float* d_yv_ = nullptr;                ///< [T, 1024]
    float* d_k_dyn_ = nullptr;             ///< [T, 32]
    float* d_v_dyn_ = nullptr;             ///< [T, 32]
    float* d_q_prep_ = nullptr;            ///< [T, 24, 128]
    uint16_t* d_q_prep_bf16_ = nullptr;    ///< [T, 24, 128]
    float* d_r_prep_ = nullptr;            ///< [T, 24, 16]
    float* d_rel_bias_ = nullptr;          ///< [T, 24, 1024]
    void* d_attn_scratch_ = nullptr;       ///< attn_decode_scratch_bytes
    void* d_prefill_swa_k_ = nullptr;      ///< shared transient SWA ring for prefill chunks (window + T)
    void* d_prefill_swa_v_ = nullptr;      ///< shared transient SWA ring for prefill chunks (window + T)
    float* d_attn_raw_ = nullptr;          ///< [T, 3072]
    float* d_proj_out_ = nullptr;          ///< [T, D]
    uint16_t* d_gemm_act_bf16_ = nullptr;  ///< [T, max_k] for cuBLAS BF16 GEMM
    float* d_logits_ = nullptr;            ///< [kMaxBatchRows, unpadded_vocab_size]

    // Shared DSpark working buffers (allocated only when model_.dspark_enabled())
    uint16_t* d_dspark_taps_[4] = {};      ///< 4 x [scratch_cap_, H] BF16 target taps
    uint16_t* d_dspark_res_ = nullptr;     ///< [W, H] BF16
    float* d_dspark_h_ = nullptr;          ///< [W, H] FP32
    float* d_dspark_qkv_ = nullptr;        ///< [W, q_size + 2*kv_size] FP32
    uint16_t* d_dspark_q_ = nullptr;       ///< [W, q_size] BF16
    uint16_t* d_dspark_k_ = nullptr;       ///< [W, kv_size] BF16
    uint16_t* d_dspark_v_ = nullptr;       ///< [W, kv_size] BF16
    float* d_dspark_attn_ = nullptr;       ///< [W, q_size] FP32
    float* d_dspark_mlp_gu_ = nullptr;     ///< [W, 2*F_draft] FP32
    float* d_dspark_mlp_h_ = nullptr;      ///< [W, F_draft] FP32
    float* d_dspark_ctx_h_ = nullptr;      ///< [kDsparkCtxChunk, H] FP32
    float* d_dspark_kv_ctx_ = nullptr;     ///< [kDsparkCtxChunk, 2*kv_size] FP32
    int32_t* d_dspark_ctx_pos_ = nullptr;  ///< [kDsparkCtxChunk] int32
    int32_t* h_dspark_ctx_pos_ = nullptr;  ///< [kDsparkCtxChunk] pinned host int32
    float* d_dspark_logits_ = nullptr;     ///< [num_drafts, V] FP32
    float* d_dspark_rnn_cat_ = nullptr;    ///< [num_drafts, 2*H] FP32
    float* d_dspark_rnn_ctx_ = nullptr;    ///< [num_drafts, 3*R] FP32
    uint16_t* d_dspark_state_[2] = {};     ///< 2 x [R] BF16
    float* d_dspark_latent_ = nullptr;     ///< [R] FP32
    float* d_dspark_blk_val_ = nullptr;    ///< [(V+7)/8] FP32
    int32_t* d_dspark_blk_idx_ = nullptr;  ///< [(V+7)/8] int32
    float* d_dspark_blk_sum_ = nullptr;    ///< [(V+7)/8] FP32
    int32_t* d_dspark_prev_tok_ = nullptr; ///< [1] int32
    int32_t* h_dspark_prev_tok_ = nullptr; ///< [1] pinned host int32
    int64_t* d_dspark_pos0_ = nullptr;     ///< [1] int64
    int64_t* h_dspark_pos0_ = nullptr;     ///< [1] pinned host int64
    int32_t* d_dspark_drafts_ = nullptr;   ///< [num_drafts] int32
    float* d_dspark_confs_ = nullptr;      ///< [num_drafts] FP32

    // Per-session DSpark KV & Markov state
    void* dspark_swa_arena_ = nullptr;
    size_t dspark_swa_bytes_ = 0;
    int dspark_swa_ring_size_ = 0;
    std::vector<uint16_t*> dspark_swa_k_;
    std::vector<uint16_t*> dspark_swa_v_;
    std::vector<std::unique_ptr<core::ElasticArray>> dspark_full_k_;
    std::vector<std::unique_ptr<core::ElasticArray>> dspark_full_v_;
    float* d_dspark_frnn_ = nullptr;       ///< [H] FP32
    int64_t dspark_ctx_len_ = 0;
    bool dspark_have_frnn_ = false;
    int64_t win_pos_ = 0;
    int win_T_ = 0;
    int win_row0_ = 0;
    bool win_taps_valid_ = false;
    int n_drafts_ = 0;
    bool draft_cached_ = false;
    int32_t h_draft_cache_[16] = {};
    float h_draft_conf_cache_[16] = {};
    const std::function<void()>* draft_launch_hook_ = nullptr;

    std::shared_ptr<InklingMoeScratch> moe_;
    std::unique_ptr<InklingCpuDoorbell> doorbell_;
    std::shared_ptr<moengine::kernels::cpu::ExpertPool> cpu_pool_;
};

}  // namespace moengine::models::inkling2
