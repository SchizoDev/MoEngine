// src/models/hy4flash/session.hpp - Hy4.1-flash ModelSession (hybrid Sparse/SWA MLA KV, SSD Engram prefetch, hybrid CPU+VRAM LatentMoE).
#pragma once

#include "moengine/core/elastic_array.hpp"
#include "moengine/kernels/cpu/pool.hpp"
#include "moengine/kernels/sampler.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/model/batch_driver.hpp"
#include "models/hy4flash/engram.hpp"
#include "models/hy4flash/model.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace moengine::models::hy4flash {

namespace kernels {
struct Hy4Doorbell;
}

struct Hy4MoeScratch;
struct Hy4PrefillStage;
struct Hy4SharedH2dSync;
struct Hy4FetchScratch;

class Hy4Session final : public model::BatchSession {
public:
    static constexpr int kMaxBatchRows = 16;
    static constexpr int kMaxChunk = 4096;
    static constexpr int kSubChunk = 512;
    static constexpr int kBaseScratch = 64;
    static constexpr int kTightScratch = kMaxBatchRows;
    static constexpr int kIdxScoreTile = 64;

    Hy4Session(Hy4Model& model, int64_t max_ctx);
    ~Hy4Session() override;

    model::Result init(Hy4Session* shared_owner = nullptr);

    int batch_rows() const override { return kMaxBatchRows; }
    bool batch_ready() const override { return true; }
    int max_window() const override { return model_.dfly_enabled() ? model_.spec_window() : 1; }
    bool slot_logit_bias() const override { return true; }

    model::Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override;
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) override;

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const float* bias, int32_t& token) override;
    void kv_trim(int64_t positions) override;
    int64_t kv_bytes() const override;
    KvAdmissionInfo kv_admission_info() const override;
    int64_t kv_ceiling() override;

    ExpertCounts expert_counts() const override {
        const auto& c = model_.expert_cache();
        return {static_cast<int64_t>(c.hits), static_cast<int64_t>(c.hits + c.misses),
                static_cast<int64_t>(c.fetched), 0};
    }
    std::vector<CardExperts> experts_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;

    // Conversation parking / checkpointing (0 SSD writes by default; host RAM only).
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;

protected:
    const char* batch_name() const override { return "hy4flash"; }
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
    struct SegSpec {
        Hy4Session* session = nullptr;
        const int32_t* tokens = nullptr;
        int n_tokens = 0;
        int64_t pos = 0;
        int32_t rope_base = -1;           // M-RoPE text position of row 0 (<0: use pos)
        const int32_t* mrope3 = nullptr;  // explicit [n_tokens, 3] host triples (image rows)
        const float* emb_rows = nullptr;  // [n_tokens, hidden] host FP32 rows (image embeddings instead of token lookup)
    };
    model::Result ensure_kv_capacity(int64_t need_tokens);
    int chunk_cap() const { return shared_owner_ ? shared_owner_->scratch_cap_ : scratch_cap_; }
    bool alloc_shared_scratch(int T);
    bool alloc_shared_host_scratch(int T);
    size_t shared_scratch_vram_bytes(int T) const;
    void free_shared_dev_scratch();
    void free_shared_host_scratch();
    void free_shared_scratch();
    void propagate_shared_from(const Hy4Session* owner);
    void propagate_shared_scratch();
    bool ensure_shared_scratch(int T);
    bool ensure_session_chunk(int T, int64_t cur_pos);
    void shrink_swa_ring_to_base(int64_t cur_pos, bool preserve_live = true);
    void shrink_shared_scratch_to_base(bool reclaim_cache = true, int target_cap = kBaseScratch);
    void release_fetch_scratch();
    model::Result ensure_idx_scores_scratch(int64_t max_end);
    void free_idx_scores_scratch();
    model::Result run_tokens(const int32_t* tokens, int T, int64_t pos, bool need_logits,
                             int32_t rope_base = -1, const int32_t* mrope3 = nullptr,
                             const float* emb_rows = nullptr);
    model::Result run_segments(const SegSpec* segs, int n_segs, bool need_logits);
    void invalidate_decode_graphs();
    void invalidate_all_decode_graphs();
    bool can_decode_doorbell(int T, int64_t pos, const int32_t* mrope3, const float* emb_rows) const;
    void record_decode_doorbell_body(int T, int ctx_bucket, bool save_cap, bool need_logits, bool use_l2_readahead);
    model::Result run_decode_doorbell(const int32_t* tokens, int T, int64_t pos, bool need_logits, int32_t rope_base);
    void bf16_linear(const float* x, const Bf16Matrix& w, float* y, int T);
    void bf16_strided_batched(const float* a_htd, bool trans_a, const uint16_t* b_hmn, bool trans_b,
                              int64_t stride_b, float* c_htn, int m, int n, int k, int batch);
    void run_moe_experts(const LayerWeights& lw, int T);
    bool run_prefill_experts_gpu(const LayerWeights& lw, int T);
    void release_prefill_stage(bool reclaim_kv = true);
    void reset_state();
    void dfly_snapshot_window(const SegSpec& seg, void* stream);

    Hy4Model& model_;
    int64_t max_ctx_ = 0;
    void* stream_ = nullptr;
    void* cublas_ = nullptr;
    bool owns_shared_ = true;
    Hy4Session* shared_owner_ = nullptr;
    std::vector<Hy4Session*> shared_siblings_;
    int scratch_cap_ = kSubChunk;      // owner: T capacity of the shared GPU scratch buffers
    int host_scratch_cap_ = 0;         // owner: monotonic T capacity of persistent pinned host scratch buffers
    int sparse_tail_cap_ = kSubChunk;  // this session: T capacity of sparse_raw_k_tail_
    int swa_ring_slots_ = 0;           // this session: slots per SWA layer ring (sliding_window + grown T)
    int64_t idx_scores_cap_tokens_ = 0;  // this session: row capacity of lazy d_idx_scores_

    // Per-session persistent state:
    // - 12 Sparse layers: elastic BF16 MLA KV [max_ctx, 576] + elastic BF16 pooled indexer K [max_ctx/4, 128]
    //   + 4-token incomplete group raw key tail [4 + kSubChunk, 128] BF16 & tail_pos3 [4, 3] int32.
    // - 30 SWA layers: fixed 512-slot BF16 MLA KV ring [512, 576] (16.88 MiB total constant).
    std::deque<core::ElasticArray> sparse_kv_;
    std::deque<core::ElasticArray> sparse_idx_k_;
    std::vector<uint16_t*> sparse_raw_k_tail_;   // [4 + kSubChunk, 128] BF16 per sparse layer (shared tail scratch past 4)
    std::vector<int32_t*> sparse_tail_pos3_;     // [4, 3] int32 per sparse layer
    uint16_t* swa_kv_rings_ = nullptr;           // [n_swa, sliding_window, 576] BF16
    uint64_t swa_kv_ring_bytes_ = 0;
    int64_t kv_backed_tokens_ = 0;
    EngramSessionState engram_state_;

    // Shared forward scratch (owned by slot 0, aliased by sibling slots)
    int32_t* d_tokens_ = nullptr;          // [kSubChunk]
    float* d_streams_ = nullptr;           // [kSubChunk, 4, hidden]
    float* d_streams_tmp_ = nullptr;       // [kSubChunk, 4, hidden]
    float* d_hc_ws_ = nullptr;             // hc_plain_workspace_floats(kSubChunk, 8)
    float* d_hc_coef_ = nullptr;           // [kSubChunk, 24]
    float* d_normed_ = nullptr;            // [kSubChunk, hidden]
    float* d_sub_out_ = nullptr;           // [kSubChunk, hidden]
    float* d_shared_out_ = nullptr;        // [kSubChunk, hidden]
    float* d_q_a_ = nullptr;               // [kSubChunk, q_lora_rank]
    float* d_q_b_ = nullptr;               // [kSubChunk, max_heads * 256]
    float* d_q_nope_ = nullptr;            // [max_heads, kSubChunk, 192]
    float* d_q_rot_ = nullptr;             // [kSubChunk, max_heads, 64]
    float* d_q_abs_ = nullptr;             // [max_heads, kSubChunk, 512]
    float* d_query_ = nullptr;             // [kSubChunk, max_heads, 576]
    float* d_kv_a_ = nullptr;              // [kSubChunk, 576]
    float* d_attn_latent_ = nullptr;       // [max_heads, kSubChunk, 512]
    float* d_attn_v_ = nullptr;            // [max_heads, kSubChunk, 256]
    float* d_attn_gate_ = nullptr;         // [kSubChunk, max_heads, 256]
    float* d_attn_gated_ = nullptr;        // [kSubChunk, max_heads, 256]
    float* d_mla_splitk_ = nullptr;        // hy4_mla_splitk_workspace_floats(16, max_heads, 512)
    uint16_t* d_gemm_act_bf16_ = nullptr;  // BF16 activation scratch for cuBLAS prefill GEMMs
    float* d_dense_pack_ = nullptr;        // [max_heads, kSubChunk, kv_lora_rank] row-tiled GEMM pack staging
    uint16_t* d_gemm_act_pad_ = nullptr;   // [max_heads, 16, kv_lora_rank] BF16 padded activations
    float* d_gemm_c_pad_ = nullptr;        // [max_heads, 16, kv_lora_rank] FP32 padded GEMM outputs
    int32_t* d_mrope_pos_ = nullptr;       // shared [kSubChunk, 3] M-RoPE (t, h, w) triples
    float* d_embed_rows_ = nullptr;        // shared [kSubChunk, hidden] FP32 image embedding rows

    // Indexer scratch
    float* d_idx_q_ = nullptr;             // [kSubChunk, 16, 128]
    float* d_idx_k_proj_ = nullptr;        // [kSubChunk, 128]
    float* d_idx_hw_ = nullptr;            // [kSubChunk, 16]
    float* d_idx_scores_ = nullptr;        // [kSubChunk, max_groups] (allocated lazily if ctx > index_topk)
    int64_t idx_scores_groups_ = 0;
    int32_t* d_topk_idx_ = nullptr;        // [kSubChunk, index_topk]
    int32_t* d_topk_cnt_ = nullptr;        // [kSubChunk]

    // Engram scratch (device + pinned host for async PleReader prefetch)
    uint16_t* d_engram_raw_ = nullptr;     // [kSubChunk, n_eg_heads, engram_head_dim] BF16
    uint8_t* d_engram_mask_ = nullptr;     // [kSubChunk]
    float* d_engram_emb_ = nullptr;        // [kSubChunk, 1536]
    float* d_engram_kv_ = nullptr;         // [kSubChunk, 5, hidden]
    uint8_t* h_engram_raw_ = nullptr;      // pinned [n_eg_layers, h_engram_raw_stride_]
    uint8_t* h_engram_mask_ = nullptr;     // pinned [n_eg_layers, kSubChunk]
    size_t h_engram_raw_stride_ = 0;       // bytes per Engram layer in h_engram_raw_

    // Dense layer 0 + MoE scratch
    float* d_dense_gate_ = nullptr;        // [kSubChunk, max(intermediate_size, moe_intermediate_size)]
    float* d_dense_up_ = nullptr;          // [kSubChunk, max(intermediate_size, moe_intermediate_size)]
    float* d_dense_h_ = nullptr;           // [kSubChunk, max(intermediate_size, moe_intermediate_size)]
    float* d_router_logits_ = nullptr;     // [kSubChunk, 512]
    int32_t* d_router_ids_ = nullptr;      // [kSubChunk, 16]
    float* d_router_w_ = nullptr;          // [kSubChunk, 16]
    float* d_latent_in_ = nullptr;         // [kSubChunk, 1536]
    float* d_experts_out_ = nullptr;       // [kSubChunk, 16, 1536]
    float* d_latent_out_ = nullptr;        // [kSubChunk, 1536]

    // GPU NVFP4 prefill/cache scratch (for experts resident in ExpertVramCache)
    void* d_fp4_a4x_ = nullptr;
    float* d_fp4_gsx_ = nullptr;
    void* d_fp4_a4h_ = nullptr;
    float* d_fp4_gsh_ = nullptr;
    float* d_fp4_h_ = nullptr;
    int32_t* d_fp4_bounds_ = nullptr;
    int32_t* d_fp4_tile_off_ = nullptr;
    int32_t* d_fp4_blk_off_ = nullptr;
    int32_t* d_fp4_ids_ = nullptr;
    int32_t* d_fp4_dst_ids_ = nullptr;
    unsigned long long* d_fp4_blobs_ = nullptr;

    // Pinned host staging for CPU NVFP4 expert execution & hot-path H2D transfers
    float* h_latent_in_ = nullptr;         // [kSubChunk, 1536]
    int32_t* h_router_ids_ = nullptr;      // [kSubChunk, 16]
    float* h_router_w_ = nullptr;          // [kSubChunk, 16]
    float* h_experts_out_ = nullptr;       // [kSubChunk, 16, 1536]
    int32_t* h_flat_tokens_ = nullptr;     // pinned [kSubChunk]
    int32_t* h_mrope_pos_ = nullptr;       // pinned [kSubChunk, 3]
    unsigned long long* h_gpu_blobs_ = nullptr;  // pinned [n_exp]
    int32_t* h_gpu_bounds_ = nullptr;      // pinned [n_exp + 1]
    int32_t* h_gpu_ids_ = nullptr;         // pinned [kSubChunk * topk]
    int32_t* h_gpu_dst_ids_ = nullptr;     // pinned [kSubChunk * topk]
    int32_t* h_cpu_pair_idx_ = nullptr;    // pinned [kSubChunk * topk]
    int32_t* d_cpu_pair_idx_ = nullptr;    // device [kSubChunk * topk]
    // Second metadata set for PCIe-fetched decode experts (run separately from VRAM-cache hits).
    unsigned long long* h_gpu_blobs2_ = nullptr;  // pinned [n_exp]
    int32_t* h_gpu_bounds2_ = nullptr;      // pinned [n_exp + 1]
    int32_t* h_gpu_ids2_ = nullptr;         // pinned [kSubChunk * topk]
    int32_t* h_gpu_dst_ids2_ = nullptr;     // pinned [kSubChunk * topk]
    int32_t* d_fp4_bounds2_ = nullptr;      // device [n_exp + 1]
    int32_t* d_fp4_tile2_ = nullptr;        // device [n_exp + 1]
    int32_t* d_fp4_blk2_ = nullptr;         // device [n_exp + 1]
    int32_t* d_fp4_ids2_ = nullptr;         // device [max_pairs]
    int32_t* d_fp4_dst_ids2_ = nullptr;     // device [max_pairs]
    unsigned long long* d_fp4_blobs2_ = nullptr;  // device [n_exp]
    void* d2h_ev_ = nullptr;               // cudaEvent_t for overlapping D2H router/latent wait with GPU shared_experts
    std::unique_ptr<moengine::kernels::cpu::ExpertPool> cpu_pool_;
    moengine::kernels::cpu::ExpertPool* cpu_pool_ptr_ = nullptr;
    std::unique_ptr<Hy4MoeScratch> moe_scratch_;
    Hy4MoeScratch* moe_scratch_ptr_ = nullptr;

    // Logits & sampler
    float* d_logits_ = nullptr;            // [kMaxBatchRows, vocab_size]
    float* d_logit_bias_ = nullptr;        // [vocab_size]
    bool has_logit_bias_ = false;
    int32_t* d_sample_out_ = nullptr;      // [kMaxBatchRows]
    int32_t* h_sample_out_ = nullptr;      // pinned [kMaxBatchRows]
    int32_t* d_history_ = nullptr;         // [kMaxBatchRows * history_cap_]
    int history_cap_ = 0;
    int logit_row_base_ = 0;
    float* d_logprob_scratch_ = nullptr;
    size_t logprob_scratch_floats_ = 0;
    int32_t* d_logprob_picks_ = nullptr;   // [kMaxBatchRows]
    float* d_logprob_out_ = nullptr;       // [kMaxBatchRows * kLogprobStride]
    bool wide_sampler_reserved_ = false;
    std::vector<int32_t> batch_drawn_;

    // ---- DFly2.1 speculative draft state (allocated only when model_.dfly_enabled()) ----
    int dfly_planes_ = 0;                       // distinct target index layers captured
    std::vector<int> producer_plane_of_layer_;  // [num_hidden_layers] -> capture plane or -1
    int dfly_win_ = 0;                          // block width W (anchor + drafts)
    int dfly_num_drafts_ = 0;                   // Q
    int dfly_topk_ = 0;                         // draft_index_topk (2176)
    float* d_df_h_ = nullptr;                   // [W, hidden] draft residual/hidden
    float* d_df_cat_ = nullptr;                 // [2 * hidden]
    float* d_df_fused_ = nullptr;               // [hidden]
    float* d_df_enorm_ = nullptr;               // [hidden]
    float* d_df_hnorm_ = nullptr;               // [hidden]
    float* d_df_emb_ = nullptr;                 // [hidden]
    float* d_df_hn_ = nullptr;                  // [hidden]
    float* d_df_en_ = nullptr;                  // [hidden]
    float* d_df_act_ = nullptr;                 // [lc_intermediate]
    float* d_df_low_ = nullptr;                 // [lc_rank]
    float* d_df_delta_ = nullptr;               // [vocab]
    float* d_df_logits_ = nullptr;              // [num_drafts, vocab]
    int32_t* d_df_tokens_ = nullptr;            // [W] block input tokens (anchor + mask ...)
    int32_t* d_df_drafts_ = nullptr;            // [num_drafts]
    float* d_df_conf_ = nullptr;                // [num_drafts]
    int32_t* d_df_rows_ = nullptr;              // [num_layers, W, draft_index_topk]
    int32_t* d_df_counts_ = nullptr;            // [num_layers, W]
    // Anchor capture (updated by every decode window, selected by decode_kept's kept count)
    float* d_cap_hidden_ = nullptr;             // [kMaxBatchRows, hidden]
    int32_t* d_cap_topk_ = nullptr;             // [dfly_planes_, kMaxBatchRows, index_topk]
    int32_t* d_cap_topk_cnt_ = nullptr;         // [dfly_planes_, kMaxBatchRows]
    int anchor_row_ = 0;
    bool have_anchor_ = false;
    // Rollback state for the last decode window (indexer tail + Engram history)
    uint16_t* d_pre_tail_ = nullptr;            // [n_sparse_layers, 4, 128]
    int32_t* d_pre_pos3_ = nullptr;             // [n_sparse_layers, 4, 3]
    uint16_t* d_win_norm_k_ = nullptr;          // [n_sparse_layers, kMaxBatchRows, 128]
    EngramSessionState engram_pre_;
    std::vector<int32_t> win_tokens_;           // [kMaxBatchRows]
    int win_T_ = 0;
    int64_t win_pos_ = 0;
    bool win_capture_ = false;
    bool win_snap_valid_ = false;
    bool cap_valid_ = false;
    int n_drafts_ = 0;
    int64_t mrope_pos_ = 0;                // M-RoPE text position of the next token (lags token index after images)
    int64_t win_mrope_base_ = 0;           // rope position at the last decode window's start (rollback)
    int32_t* d_win_pos3_ = nullptr;        // per-session [kMaxBatchRows, 3] M-RoPE triples of the last window
    // Shared double-buffered prefill GPU expert streaming & H2D sync state (owned by slot 0, aliased by siblings).
    std::unique_ptr<Hy4PrefillStage> prefill_stage_;
    Hy4PrefillStage* prefill_stage_ptr_ = nullptr;
    std::unique_ptr<Hy4SharedH2dSync> h2d_sync_;
    Hy4SharedH2dSync* h2d_sync_ptr_ = nullptr;
    // Non-evicting PCIe fetch scratch for selected decode misses (owned by slot 0, aliased by siblings).
    std::unique_ptr<Hy4FetchScratch> fetch_scratch_;
    Hy4FetchScratch* fetch_scratch_ptr_ = nullptr;

    // ---- Zero-sync CUDA Graph + mapped-memory doorbell decode state ----
    static constexpr int kDoorbellMaxT = 8;
    static constexpr int kDecodeCtxBuckets = 10;
    // Shared (owned by slot 0, aliased by siblings):
    kernels::Hy4Doorbell* h_doorbell_ = nullptr;
    kernels::Hy4Doorbell* d_doorbell_ = nullptr;
    int32_t* h_pos_ = nullptr;
    int32_t* d_pos_ = nullptr;
    int32_t* h_rope_pos_ = nullptr;
    int32_t* d_rope_pos_ = nullptr;
    uint32_t* h_win_id_ = nullptr;
    uint32_t* d_win_id_ = nullptr;
    uint16_t* d_engram_raw_db_ = nullptr;   // [n_eg_layers, kDoorbellMaxT * n_eg_heads * eg_head_dim] BF16
    uint8_t* d_engram_mask_db_ = nullptr;   // [n_eg_layers, kDoorbellMaxT] uint8
    size_t engram_db_raw_elems_ = 0;        // uint16_t elements per Engram layer in d_engram_raw_db_
    // Per-session captured decode graphs (keyed by [T][ctx_bucket][save_cap][need_logits]):
    void* decode_graphs_[kDoorbellMaxT + 1][kDecodeCtxBuckets][2][2] = {};
    bool graph_capture_failed_[kDoorbellMaxT + 1][kDecodeCtxBuckets][2][2] = {};
    std::string cuda_err_;
};

}  // namespace moengine::models::hy4flash
