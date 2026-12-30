// src/models/hy4flash/session_init.cpp - Hy4Session lifecycle, scratch allocation, and init.
#include "models/hy4flash/session_internal.hpp"

namespace moengine::models::hy4flash {

// ---- Hy4Session ----

Hy4Session::Hy4Session(Hy4Model& model, int64_t max_ctx) : model_(model), max_ctx_(max_ctx) {}

Hy4Session::~Hy4Session() {
    if (owns_shared_ && h_doorbell_) {
        std::atomic_ref<uint32_t>(h_doorbell_->abort_flag).store(1u, std::memory_order_release);
    }
    if (stream_) {
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));  // sync-ok: teardown before destroying captured graphs & pinned buffers
    }
    invalidate_decode_graphs();

    auto freep = [](auto*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    auto freeh = [](auto*& p) {
        if (p) {
            cudaFreeHost(p);
            p = nullptr;
        }
    };
    for (auto* p : sparse_raw_k_tail_) if (p) cudaFree(p);
    for (auto* p : sparse_tail_pos3_) if (p) cudaFree(p);
    sparse_raw_k_tail_.clear();
    sparse_tail_pos3_.clear();
    freep(swa_kv_rings_);
    freep(d_logit_bias_);
    freep(d_win_pos3_);

    if (owns_shared_) {
        freep(d_idx_scores_);
        freep(d_dense_pack_);
        freep(d_tokens_);
        freep(d_streams_);
        freep(d_streams_tmp_);
        freep(d_hc_ws_);
        freep(d_hc_coef_);
        freep(d_normed_);
        freep(d_sub_out_);
        freep(d_shared_out_);
        freep(d_q_a_);
        freep(d_q_b_);
        freep(d_q_nope_);
        freep(d_q_rot_);
        freep(d_q_abs_);
        freep(d_query_);
        freep(d_kv_a_);
        freep(d_attn_latent_);
        freep(d_attn_v_);
        freep(d_attn_gate_);
        freep(d_attn_gated_);
        freep(d_mla_splitk_);
        freep(d_gemm_act_bf16_);
        freep(d_idx_q_);
        freep(d_idx_k_proj_);
        freep(d_idx_hw_);
        freep(d_topk_idx_);
        freep(d_topk_cnt_);
        freep(d_engram_raw_);
        freep(d_engram_mask_);
        freep(d_engram_emb_);
        freep(d_engram_kv_);
        freep(d_dense_gate_);
        freep(d_dense_up_);
        freep(d_dense_h_);
        freep(d_router_logits_);
        freep(d_router_ids_);
        freep(d_router_w_);
        freep(d_latent_in_);
        freep(d_experts_out_);
        freep(d_latent_out_);
        freep(d_fp4_a4x_);
        freep(d_fp4_gsx_);
        freep(d_fp4_a4h_);
        freep(d_fp4_gsh_);
        freep(d_fp4_h_);
        freep(d_fp4_bounds_);
        freep(d_fp4_tile_off_);
        freep(d_fp4_blk_off_);
        freep(d_fp4_ids_);
        freep(d_fp4_dst_ids_);
        freep(d_fp4_blobs_);
        freep(d_cpu_pair_idx_);
        freep(d_gemm_act_pad_);
        freep(d_gemm_c_pad_);
        freep(d_mrope_pos_);
        freep(d_embed_rows_);
        freep(d_logits_);
        freep(d_sample_out_);
        freep(d_history_);
        freep(d_logprob_scratch_);
        freep(d_logprob_picks_);
        freep(d_logprob_out_);
        if (h2d_sync_) {
            if (h2d_sync_->inputs_recorded && h2d_sync_->inputs_ev) {
                cudaEventSynchronize(static_cast<cudaEvent_t>(h2d_sync_->inputs_ev));  // sync-ok: teardown before freeing pinned host inputs
            }
            for (size_t i = 0; i < h2d_sync_->engram_ev.size(); ++i) {
                if (h2d_sync_->engram_recorded[i] && h2d_sync_->engram_ev[i]) {
                    cudaEventSynchronize(static_cast<cudaEvent_t>(h2d_sync_->engram_ev[i]));  // sync-ok: teardown before freeing pinned Engram buffers
                }
                if (h2d_sync_->engram_ev[i]) {
                    cudaEventDestroy(static_cast<cudaEvent_t>(h2d_sync_->engram_ev[i]));
                    h2d_sync_->engram_ev[i] = nullptr;
                }
            }
            if (h2d_sync_->inputs_ev) {
                cudaEventDestroy(static_cast<cudaEvent_t>(h2d_sync_->inputs_ev));
                h2d_sync_->inputs_ev = nullptr;
            }
            h2d_sync_.reset();
            h2d_sync_ptr_ = nullptr;
        }
        freeh(h_latent_in_);
        freeh(h_router_ids_);
        freeh(h_router_w_);
        freeh(h_experts_out_);
        freeh(h_flat_tokens_);
        freeh(h_mrope_pos_);
        freeh(h_gpu_blobs_);
        freeh(h_gpu_bounds_);
        freeh(h_gpu_ids_);
        freeh(h_gpu_dst_ids_);
        freeh(h_cpu_pair_idx_);
        freeh(h_engram_raw_);
        freeh(h_engram_mask_);
        freeh(h_gpu_blobs2_);
        freeh(h_gpu_bounds2_);
        freeh(h_gpu_ids2_);
        freeh(h_gpu_dst_ids2_);
        freeh(h_doorbell_);
        d_doorbell_ = nullptr;
        freeh(h_pos_);
        freeh(h_rope_pos_);
        freeh(h_win_id_);
        freeh(h_sample_out_);
        freep(d_pos_);
        freep(d_rope_pos_);
        freep(d_win_id_);
        freep(d_engram_raw_db_);
        freep(d_engram_mask_db_);
        engram_db_raw_elems_ = 0;
        freep(d_fp4_bounds2_);
        freep(d_fp4_tile2_);
        freep(d_fp4_blk2_);
        freep(d_fp4_ids2_);
        freep(d_fp4_dst_ids2_);
        freep(d_fp4_blobs2_);
        if (d2h_ev_) {
            cudaEventDestroy(static_cast<cudaEvent_t>(d2h_ev_));
            d2h_ev_ = nullptr;
        }
        if (prefill_stage_) {
            release_prefill_stage(/*reclaim_kv=*/false);
            for (int b = 0; b < 2; ++b) {
                freeh(prefill_stage_->h_bounds[b]);
                freeh(prefill_stage_->h_ids[b]);
                freeh(prefill_stage_->h_dst_ids[b]);
                freeh(prefill_stage_->h_blobs[b]);
                freep(prefill_stage_->d_bounds[b]);
                freep(prefill_stage_->d_ids[b]);
                freep(prefill_stage_->d_dst_ids[b]);
                freep(prefill_stage_->d_blobs[b]);
                if (prefill_stage_->copy_done[b]) {
                    cudaEventDestroy(static_cast<cudaEvent_t>(prefill_stage_->copy_done[b]));
                    prefill_stage_->copy_done[b] = nullptr;
                }
                if (prefill_stage_->compute_done[b]) {
                    cudaEventDestroy(static_cast<cudaEvent_t>(prefill_stage_->compute_done[b]));
                    prefill_stage_->compute_done[b] = nullptr;
                }
            }
            if (prefill_stage_->copy_stream) {
                cudaStreamDestroy(static_cast<cudaStream_t>(prefill_stage_->copy_stream));
                prefill_stage_->copy_stream = nullptr;
            }
            prefill_stage_.reset();
            prefill_stage_ptr_ = nullptr;
        }
        if (fetch_scratch_) {
            if (fetch_scratch_->copy_stream) {
                cudaStreamSynchronize(static_cast<cudaStream_t>(fetch_scratch_->copy_stream));  // sync-ok: teardown before freeing fetch scratch
            }
            if (fetch_scratch_->release_ev) {
                cudaEventDestroy(static_cast<cudaEvent_t>(fetch_scratch_->release_ev));
                fetch_scratch_->release_ev = nullptr;
            }
            if (fetch_scratch_->copy_ev) {
                cudaEventDestroy(static_cast<cudaEvent_t>(fetch_scratch_->copy_ev));
                fetch_scratch_->copy_ev = nullptr;
            }
            if (fetch_scratch_->copy_stream) {
                cudaStreamDestroy(static_cast<cudaStream_t>(fetch_scratch_->copy_stream));
                fetch_scratch_->copy_stream = nullptr;
            }
            if (fetch_scratch_->buf) {
                cudaFree(fetch_scratch_->buf);
                fetch_scratch_->buf = nullptr;
            }
            fetch_scratch_.reset();
            fetch_scratch_ptr_ = nullptr;
        }
        cpu_pool_.reset();
        moe_scratch_.reset();
    }
    if (cublas_) {
        cublasDestroy(static_cast<cublasHandle_t>(cublas_));
        cublas_ = nullptr;
    }
    if (stream_) {
        cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
        stream_ = nullptr;
    }
}


// ---- Shared dynamic scratch (default kSubChunk tokens; grows up to kMaxChunk for large prompt chunks) ----

void Hy4Session::propagate_shared_from(const Hy4Session* owner) {
    if (!owner || owner == this) return;
    d_tokens_ = owner->d_tokens_;
    d_streams_ = owner->d_streams_;
    d_streams_tmp_ = owner->d_streams_tmp_;
    d_hc_ws_ = owner->d_hc_ws_;
    d_hc_coef_ = owner->d_hc_coef_;
    d_normed_ = owner->d_normed_;
    d_sub_out_ = owner->d_sub_out_;
    d_shared_out_ = owner->d_shared_out_;
    d_q_a_ = owner->d_q_a_;
    d_q_b_ = owner->d_q_b_;
    d_q_nope_ = owner->d_q_nope_;
    d_q_rot_ = owner->d_q_rot_;
    d_q_abs_ = owner->d_q_abs_;
    d_query_ = owner->d_query_;
    d_kv_a_ = owner->d_kv_a_;
    d_attn_latent_ = owner->d_attn_latent_;
    d_attn_v_ = owner->d_attn_v_;
    d_attn_gate_ = owner->d_attn_gate_;
    d_attn_gated_ = owner->d_attn_gated_;
    d_mla_splitk_ = owner->d_mla_splitk_;
    d_gemm_act_bf16_ = owner->d_gemm_act_bf16_;
    d_dense_pack_ = owner->d_dense_pack_;
    d_gemm_act_pad_ = owner->d_gemm_act_pad_;
    d_gemm_c_pad_ = owner->d_gemm_c_pad_;
    d_mrope_pos_ = owner->d_mrope_pos_;
    d_embed_rows_ = owner->d_embed_rows_;
    d_idx_q_ = owner->d_idx_q_;
    d_idx_k_proj_ = owner->d_idx_k_proj_;
    d_idx_hw_ = owner->d_idx_hw_;
    d_idx_scores_ = owner->d_idx_scores_;
    idx_scores_groups_ = owner->idx_scores_groups_;
    idx_scores_cap_tokens_ = owner->idx_scores_cap_tokens_;
    d_topk_idx_ = owner->d_topk_idx_;
    d_topk_cnt_ = owner->d_topk_cnt_;
    d_engram_raw_ = owner->d_engram_raw_;
    d_engram_mask_ = owner->d_engram_mask_;
    d_engram_emb_ = owner->d_engram_emb_;
    d_engram_kv_ = owner->d_engram_kv_;
    d_dense_gate_ = owner->d_dense_gate_;
    d_dense_up_ = owner->d_dense_up_;
    d_dense_h_ = owner->d_dense_h_;
    d_router_logits_ = owner->d_router_logits_;
    d_router_ids_ = owner->d_router_ids_;
    d_router_w_ = owner->d_router_w_;
    d_latent_in_ = owner->d_latent_in_;
    d_experts_out_ = owner->d_experts_out_;
    d_latent_out_ = owner->d_latent_out_;
    d_fp4_a4x_ = owner->d_fp4_a4x_;
    d_fp4_gsx_ = owner->d_fp4_gsx_;
    d_fp4_a4h_ = owner->d_fp4_a4h_;
    d_fp4_gsh_ = owner->d_fp4_gsh_;
    d_fp4_h_ = owner->d_fp4_h_;
    d_fp4_bounds_ = owner->d_fp4_bounds_;
    d_fp4_tile_off_ = owner->d_fp4_tile_off_;
    d_fp4_blk_off_ = owner->d_fp4_blk_off_;
    d_fp4_ids_ = owner->d_fp4_ids_;
    d_fp4_dst_ids_ = owner->d_fp4_dst_ids_;
    d_fp4_blobs_ = owner->d_fp4_blobs_;
    d_logits_ = owner->d_logits_;
    d_sample_out_ = owner->d_sample_out_;
    h_sample_out_ = owner->h_sample_out_;
    d_logprob_picks_ = owner->d_logprob_picks_;
    d_logprob_out_ = owner->d_logprob_out_;
    h_latent_in_ = owner->h_latent_in_;
    h_router_ids_ = owner->h_router_ids_;
    h_router_w_ = owner->h_router_w_;
    h_experts_out_ = owner->h_experts_out_;
    h_flat_tokens_ = owner->h_flat_tokens_;
    h_mrope_pos_ = owner->h_mrope_pos_;
    h_gpu_blobs_ = owner->h_gpu_blobs_;
    h_gpu_bounds_ = owner->h_gpu_bounds_;
    h_gpu_ids_ = owner->h_gpu_ids_;
    h_gpu_dst_ids_ = owner->h_gpu_dst_ids_;
    h_cpu_pair_idx_ = owner->h_cpu_pair_idx_;
    d_cpu_pair_idx_ = owner->d_cpu_pair_idx_;
    h_gpu_blobs2_ = owner->h_gpu_blobs2_;
    h_gpu_bounds2_ = owner->h_gpu_bounds2_;
    h_gpu_ids2_ = owner->h_gpu_ids2_;
    h_gpu_dst_ids2_ = owner->h_gpu_dst_ids2_;
    d_fp4_bounds2_ = owner->d_fp4_bounds2_;
    d_fp4_tile2_ = owner->d_fp4_tile2_;
    d_fp4_blk2_ = owner->d_fp4_blk2_;
    d_fp4_ids2_ = owner->d_fp4_ids2_;
    d_fp4_dst_ids2_ = owner->d_fp4_dst_ids2_;
    d_fp4_blobs2_ = owner->d_fp4_blobs2_;
    fetch_scratch_ptr_ = owner->fetch_scratch_ptr_;
    h_engram_raw_ = owner->h_engram_raw_;
    h_engram_mask_ = owner->h_engram_mask_;
    h_engram_raw_stride_ = owner->h_engram_raw_stride_;
    d2h_ev_ = owner->d2h_ev_;
    cpu_pool_ptr_ = owner->cpu_pool_ptr_;
    moe_scratch_ptr_ = owner->moe_scratch_ptr_;
    prefill_stage_ptr_ = owner->prefill_stage_ptr_;
    h2d_sync_ptr_ = owner->h2d_sync_ptr_;
    h_doorbell_ = owner->h_doorbell_;
    d_doorbell_ = owner->d_doorbell_;
    h_pos_ = owner->h_pos_;
    d_pos_ = owner->d_pos_;
    h_rope_pos_ = owner->h_rope_pos_;
    d_rope_pos_ = owner->d_rope_pos_;
    h_win_id_ = owner->h_win_id_;
    d_win_id_ = owner->d_win_id_;
    d_engram_raw_db_ = owner->d_engram_raw_db_;
    d_engram_mask_db_ = owner->d_engram_mask_db_;
    engram_db_raw_elems_ = owner->engram_db_raw_elems_;
}

void Hy4Session::invalidate_decode_graphs() {
    for (int t = 0; t <= kDoorbellMaxT; ++t) {
        for (int b = 0; b < kDecodeCtxBuckets; ++b) {
            for (int c = 0; c < 2; ++c) {
                for (int l = 0; l < 2; ++l) {
                    if (decode_graphs_[t][b][c][l]) {
                        cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(decode_graphs_[t][b][c][l]));
                        decode_graphs_[t][b][c][l] = nullptr;
                    }
                    graph_capture_failed_[t][b][c][l] = false;
                }
            }
        }
    }
}

void Hy4Session::invalidate_all_decode_graphs() {
    invalidate_decode_graphs();
    for (Hy4Session* sib : shared_siblings_) {
        if (sib) sib->invalidate_decode_graphs();
    }
}

void Hy4Session::propagate_shared_scratch() {
    for (Hy4Session* sib : shared_siblings_) sib->propagate_shared_from(this);
}

void Hy4Session::free_shared_dev_scratch() {
    invalidate_all_decode_graphs();
    auto fd = [](auto*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    fd(d_tokens_);
    fd(d_streams_);
    fd(d_streams_tmp_);
    fd(d_hc_ws_);
    fd(d_hc_coef_);
    fd(d_normed_);
    fd(d_sub_out_);
    fd(d_shared_out_);
    fd(d_q_a_);
    fd(d_q_b_);
    fd(d_q_nope_);
    fd(d_q_rot_);
    fd(d_q_abs_);
    fd(d_query_);
    fd(d_kv_a_);
    fd(d_attn_latent_);
    fd(d_attn_v_);
    fd(d_attn_gate_);
    fd(d_attn_gated_);
    fd(d_gemm_act_bf16_);
    fd(d_dense_pack_);
    fd(d_mrope_pos_);
    fd(d_embed_rows_);
    fd(d_idx_q_);
    fd(d_idx_k_proj_);
    fd(d_idx_hw_);
    fd(d_topk_idx_);
    fd(d_topk_cnt_);
    fd(d_engram_raw_);
    fd(d_engram_mask_);
    fd(d_engram_emb_);
    fd(d_engram_kv_);
    fd(d_dense_gate_);
    fd(d_dense_up_);
    fd(d_dense_h_);
    fd(d_router_logits_);
    fd(d_router_ids_);
    fd(d_router_w_);
    fd(d_latent_in_);
    fd(d_experts_out_);
    fd(d_latent_out_);
    fd(d_fp4_a4x_);
    fd(d_fp4_gsx_);
    fd(d_fp4_a4h_);
    fd(d_fp4_gsh_);
    fd(d_fp4_h_);
    fd(d_fp4_ids_);
    fd(d_fp4_dst_ids_);
    fd(d_fp4_ids2_);
    fd(d_fp4_dst_ids2_);
    fd(d_cpu_pair_idx_);
    if (prefill_stage_) {
        for (int b = 0; b < 2; ++b) {
            fd(prefill_stage_->d_ids[b]);
            fd(prefill_stage_->d_dst_ids[b]);
        }
    }
    scratch_cap_ = 0;
}

void Hy4Session::free_shared_host_scratch() {
    auto fh = [](auto*& p) {
        if (p) {
            cudaFreeHost(p);
            p = nullptr;
        }
    };
    fh(h_latent_in_);
    fh(h_router_ids_);
    fh(h_router_w_);
    fh(h_experts_out_);
    fh(h_flat_tokens_);
    fh(h_mrope_pos_);
    fh(h_gpu_ids_);
    fh(h_gpu_dst_ids_);
    fh(h_cpu_pair_idx_);
    fh(h_gpu_ids2_);
    fh(h_gpu_dst_ids2_);
    fh(h_engram_raw_);
    fh(h_engram_mask_);
    h_engram_raw_stride_ = 0;
    if (prefill_stage_) {
        for (int b = 0; b < 2; ++b) {
            fh(prefill_stage_->h_ids[b]);
            fh(prefill_stage_->h_dst_ids[b]);
        }
    }
    if (moe_scratch_) {
        moe_scratch_->act_buf.clear();
        moe_scratch_->act_buf.shrink_to_fit();
        moe_scratch_->tok_need_cpu.clear();
        moe_scratch_->tok_need_cpu.shrink_to_fit();
    }
    host_scratch_cap_ = 0;
}

void Hy4Session::free_shared_scratch() {
    free_shared_dev_scratch();
    free_shared_host_scratch();
}

size_t Hy4Session::shared_scratch_vram_bytes(int T) const {
    if (T <= 0) return 0;
    const Hy4Meta& m = model_.meta();
    const size_t H = static_cast<size_t>(m.hidden_size);
    const size_t max_heads = static_cast<size_t>(std::max(m.num_attention_heads, m.swa_num_attention_heads));
    const size_t max_ff = static_cast<size_t>(std::max(m.intermediate_size, m.moe_intermediate_size * m.n_shared_experts));
    const size_t latent = static_cast<size_t>(m.routed_expert_hidden_size);
    const size_t topk = static_cast<size_t>(std::max(1, m.num_experts_per_tok));
    const size_t n_exp = static_cast<size_t>(std::max(1, m.n_routed_experts));
    const size_t gemm_max_cols = static_cast<size_t>(std::max({
        m.hidden_size, static_cast<int>(max_ff), static_cast<int>(max_heads) * m.v_head_dim,
        static_cast<int>(max_heads) * m.kv_lora_rank, static_cast<int>(max_heads) * m.qk_nope_head_dim,
        m.q_lora_rank}));
    const size_t Tu = static_cast<size_t>(T);
    const size_t max_pairs = Tu * topk;
    const auto& eg_tbl = model_.engram_tables();
    const int meta_eg_heads = std::max(0, m.engram_max_ngram_size - 1) * std::max(0, m.engram_n_head_per_ngram);
    const size_t n_eg_heads = static_cast<size_t>(std::max(meta_eg_heads, eg_tbl.total_heads()));
    const size_t eg_head_dim = static_cast<size_t>(std::max(std::max(0, m.engram_head_dim), eg_tbl.head_dim()));

    size_t b = 0;
    b += Tu * sizeof(int32_t);
    b += 2u * Tu * kHcMult * H * sizeof(float);
    b += moengine::kernels::hc_plain_workspace_floats(T, 8) * sizeof(float);
    b += Tu * moengine::kernels::kHcCoef * sizeof(float);
    b += 3u * Tu * H * sizeof(float);
    b += Tu * static_cast<size_t>(m.q_lora_rank) * sizeof(float);
    b += Tu * max_heads * static_cast<size_t>(m.qk_head_dim()) * sizeof(float);
    b += max_heads * Tu * static_cast<size_t>(m.qk_nope_head_dim) * sizeof(float);
    b += Tu * max_heads * static_cast<size_t>(m.qk_rope_head_dim) * sizeof(float);
    b += max_heads * Tu * static_cast<size_t>(m.kv_lora_rank) * sizeof(float);
    b += Tu * max_heads * static_cast<size_t>(m.kv_latent_dim()) * sizeof(float);
    b += Tu * static_cast<size_t>(m.kv_latent_dim()) * sizeof(float);
    b += max_heads * Tu * static_cast<size_t>(m.kv_lora_rank) * sizeof(float);
    b += 3u * max_heads * Tu * static_cast<size_t>(m.v_head_dim) * sizeof(float);
    b += Tu * gemm_max_cols * sizeof(uint16_t);
    b += Tu * 3u * sizeof(int32_t);
    b += Tu * H * sizeof(float);
    b += Tu * static_cast<size_t>(m.index_n_heads) * static_cast<size_t>(m.index_head_dim) * sizeof(float);
    b += Tu * static_cast<size_t>(m.index_head_dim) * sizeof(float);
    b += Tu * static_cast<size_t>(m.index_n_heads) * sizeof(float);
    b += Tu * static_cast<size_t>(m.index_topk) * sizeof(int32_t);
    b += Tu * sizeof(int32_t);
    if (n_eg_heads > 0 && eg_head_dim > 0) b += Tu * n_eg_heads * eg_head_dim * sizeof(uint16_t);
    b += Tu * sizeof(uint8_t);
    b += Tu * static_cast<size_t>(std::max(1, m.engram_embed_dim())) * sizeof(float);
    b += Tu * (kHcMult + 1u) * H * sizeof(float);
    b += 3u * Tu * max_ff * sizeof(float);
    b += Tu * n_exp * sizeof(float);
    b += max_pairs * (sizeof(int32_t) + sizeof(float));
    b += 2u * Tu * latent * sizeof(float);
    b += max_pairs * latent * sizeof(float);
    b += moengine::prefill::fp4::token_bytes(T, static_cast<int>(latent) * 2);
    b += Tu * sizeof(float);
    b += moengine::prefill::fp4::a4_bytes(static_cast<int>(max_pairs), m.moe_intermediate_size * 2, static_cast<int>(n_exp));
    b += moengine::prefill::fp4::scale_count(static_cast<int>(max_pairs), static_cast<int>(n_exp)) * sizeof(float);
    b += max_pairs * static_cast<size_t>(m.moe_intermediate_size) * sizeof(float);
    b += 5u * max_pairs * sizeof(int32_t);
    if (T > kSubChunk) b += max_heads * static_cast<size_t>(kSubChunk) * static_cast<size_t>(m.kv_lora_rank) * sizeof(float);
    if (prefill_stage_) b += 4u * max_pairs * sizeof(int32_t);
    return b + (64ull << 20);  // alignment & allocator granularity cushion
}

bool Hy4Session::alloc_shared_host_scratch(int T) {
    if (T <= 0) return false;
    if (T <= host_scratch_cap_) return true;
    free_shared_host_scratch();
    const Hy4Meta& m = model_.meta();
    const int latent = m.routed_expert_hidden_size;
    const int topk = std::max(1, m.num_experts_per_tok);
    const int max_pairs = T * topk;
    const auto& eg_tbl = model_.engram_tables();
    const int n_eg_layers = eg_tbl.num_layers();
    const int meta_eg_heads = std::max(0, m.engram_max_ngram_size - 1) * std::max(0, m.engram_n_head_per_ngram);
    const int n_eg_heads = std::max(meta_eg_heads, eg_tbl.total_heads());
    const int eg_head_dim = std::max(std::max(0, m.engram_head_dim), eg_tbl.head_dim());

    auto alloc_host = [&](auto*& p, size_t count) -> bool {
        if (cudaMallocHost(&p, count * sizeof(*p)) != cudaSuccess) {
            p = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };

    bool ok = true;
    ok &= alloc_host(h_latent_in_, static_cast<size_t>(T) * latent);
    ok &= alloc_host(h_router_ids_, static_cast<size_t>(T) * topk);
    ok &= alloc_host(h_router_w_, static_cast<size_t>(T) * topk);
    ok &= alloc_host(h_experts_out_, static_cast<size_t>(T) * topk * latent);
    ok &= alloc_host(h_flat_tokens_, static_cast<size_t>(T));
    ok &= alloc_host(h_mrope_pos_, static_cast<size_t>(T) * 3);
    ok &= alloc_host(h_gpu_ids_, static_cast<size_t>(max_pairs));
    ok &= alloc_host(h_gpu_dst_ids_, static_cast<size_t>(max_pairs));
    ok &= alloc_host(h_cpu_pair_idx_, static_cast<size_t>(max_pairs));
    ok &= alloc_host(h_gpu_ids2_, static_cast<size_t>(max_pairs));
    ok &= alloc_host(h_gpu_dst_ids2_, static_cast<size_t>(max_pairs));
    if (n_eg_layers > 0) {
        h_engram_raw_stride_ = static_cast<size_t>(T) * static_cast<size_t>(n_eg_heads) *
                               static_cast<size_t>(eg_head_dim) * 2u;
        ok &= alloc_host(h_engram_raw_, static_cast<size_t>(n_eg_layers) * h_engram_raw_stride_);
        ok &= alloc_host(h_engram_mask_, static_cast<size_t>(n_eg_layers) * static_cast<size_t>(T));
    }
    if (prefill_stage_) {
        for (int b = 0; b < 2; ++b) {
            ok &= alloc_host(prefill_stage_->h_ids[b], static_cast<size_t>(max_pairs));
            ok &= alloc_host(prefill_stage_->h_dst_ids[b], static_cast<size_t>(max_pairs));
        }
    }
    if (moe_scratch_) {
        const size_t act_stride = (model_.cpu_expert_fmt().act_bytes + 63u) & ~63u;
        moe_scratch_->act_buf.resize(static_cast<size_t>(T) * act_stride);
        moe_scratch_->tok_need_cpu.resize(static_cast<size_t>(T), 0);
        moe_scratch_->pool_jobs.reserve(static_cast<size_t>(max_pairs));
    }
    if (!ok) {
        free_shared_host_scratch();
        return false;
    }
    host_scratch_cap_ = T;
    return true;
}

bool Hy4Session::alloc_shared_scratch(int T) {
    if (T <= 0) return false;
    const Hy4Meta& m = model_.meta();
    const int H = m.hidden_size;
    const int max_heads = std::max(m.num_attention_heads, m.swa_num_attention_heads);
    const int max_ff = std::max(m.intermediate_size, m.moe_intermediate_size * m.n_shared_experts);
    const int latent = m.routed_expert_hidden_size;
    const int topk = std::max(1, m.num_experts_per_tok);
    const int n_exp = std::max(1, m.n_routed_experts);
    const size_t gemm_max_cols = static_cast<size_t>(std::max({
        H, max_ff, max_heads * m.v_head_dim, max_heads * m.kv_lora_rank, max_heads * m.qk_nope_head_dim, m.q_lora_rank}));
    const int max_pairs = T * topk;

    auto alloc_dev = [&](auto*& p, size_t count) -> bool {
        if (cudaMalloc(&p, count * sizeof(*p)) != cudaSuccess) {
            p = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    auto alloc_raw = [&](void*& p, size_t bytes) -> bool {
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            p = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };

    bool ok = true;
    ok &= alloc_dev(d_tokens_, static_cast<size_t>(T));
    ok &= alloc_dev(d_streams_, static_cast<size_t>(T) * kHcMult * H);
    ok &= alloc_dev(d_streams_tmp_, static_cast<size_t>(T) * kHcMult * H);
    ok &= alloc_dev(d_hc_ws_, moengine::kernels::hc_plain_workspace_floats(T, 8));
    ok &= alloc_dev(d_hc_coef_, static_cast<size_t>(T) * moengine::kernels::kHcCoef);
    ok &= alloc_dev(d_normed_, static_cast<size_t>(T) * H);
    ok &= alloc_dev(d_sub_out_, static_cast<size_t>(T) * H);
    ok &= alloc_dev(d_shared_out_, static_cast<size_t>(T) * H);
    ok &= alloc_dev(d_q_a_, static_cast<size_t>(T) * m.q_lora_rank);
    ok &= alloc_dev(d_q_b_, static_cast<size_t>(T) * max_heads * m.qk_head_dim());
    ok &= alloc_dev(d_q_nope_, static_cast<size_t>(max_heads) * T * m.qk_nope_head_dim);
    ok &= alloc_dev(d_q_rot_, static_cast<size_t>(T) * max_heads * m.qk_rope_head_dim);
    ok &= alloc_dev(d_q_abs_, static_cast<size_t>(max_heads) * T * m.kv_lora_rank);
    ok &= alloc_dev(d_query_, static_cast<size_t>(T) * max_heads * m.kv_latent_dim());
    ok &= alloc_dev(d_kv_a_, static_cast<size_t>(T) * m.kv_latent_dim());
    ok &= alloc_dev(d_attn_latent_, static_cast<size_t>(max_heads) * T * m.kv_lora_rank);
    ok &= alloc_dev(d_attn_v_, static_cast<size_t>(max_heads) * T * m.v_head_dim);
    ok &= alloc_dev(d_attn_gate_, static_cast<size_t>(T) * max_heads * m.v_head_dim);
    ok &= alloc_dev(d_attn_gated_, static_cast<size_t>(T) * max_heads * m.v_head_dim);
    ok &= alloc_dev(d_gemm_act_bf16_, static_cast<size_t>(T) * gemm_max_cols);
    if (T > kSubChunk) {
        ok &= alloc_dev(d_dense_pack_, static_cast<size_t>(max_heads) * kSubChunk * m.kv_lora_rank);
    }
    ok &= alloc_dev(d_mrope_pos_, static_cast<size_t>(T) * 3);
    ok &= alloc_dev(d_embed_rows_, static_cast<size_t>(T) * H);
    ok &= alloc_dev(d_idx_q_, static_cast<size_t>(T) * m.index_n_heads * m.index_head_dim);
    ok &= alloc_dev(d_idx_k_proj_, static_cast<size_t>(T) * m.index_head_dim);
    ok &= alloc_dev(d_idx_hw_, static_cast<size_t>(T) * m.index_n_heads);
    ok &= alloc_dev(d_topk_idx_, static_cast<size_t>(T) * m.index_topk);
    ok &= alloc_dev(d_topk_cnt_, static_cast<size_t>(T));

    const auto& eg_tbl = model_.engram_tables();
    const int n_eg_layers = eg_tbl.num_layers();
    const int meta_eg_heads = std::max(0, m.engram_max_ngram_size - 1) * std::max(0, m.engram_n_head_per_ngram);
    const int n_eg_heads = std::max(meta_eg_heads, eg_tbl.total_heads());
    const int eg_head_dim = std::max(std::max(0, m.engram_head_dim), eg_tbl.head_dim());
    if (n_eg_layers > 0 && (n_eg_heads <= 0 || eg_head_dim <= 0)) {
        free_shared_dev_scratch();
        return false;
    }
    if (n_eg_heads > 0 && eg_head_dim > 0) {
        ok &= alloc_dev(d_engram_raw_, static_cast<size_t>(T) * static_cast<size_t>(n_eg_heads) *
                                           static_cast<size_t>(eg_head_dim));
    }
    ok &= alloc_dev(d_engram_mask_, static_cast<size_t>(T));
    ok &= alloc_dev(d_engram_emb_, static_cast<size_t>(T) * static_cast<size_t>(std::max(1, m.engram_embed_dim())));
    ok &= alloc_dev(d_engram_kv_, static_cast<size_t>(T) * (kHcMult + 1) * H);
    ok &= alloc_dev(d_dense_gate_, static_cast<size_t>(T) * max_ff);
    ok &= alloc_dev(d_dense_up_, static_cast<size_t>(T) * max_ff);
    ok &= alloc_dev(d_dense_h_, static_cast<size_t>(T) * max_ff);
    ok &= alloc_dev(d_router_logits_, static_cast<size_t>(T) * std::max(1, m.n_routed_experts));
    ok &= alloc_dev(d_router_ids_, static_cast<size_t>(T) * topk);
    ok &= alloc_dev(d_router_w_, static_cast<size_t>(T) * topk);
    ok &= alloc_dev(d_latent_in_, static_cast<size_t>(T) * latent);
    ok &= alloc_dev(d_experts_out_, static_cast<size_t>(T) * topk * latent);
    ok &= alloc_dev(d_latent_out_, static_cast<size_t>(T) * latent);

    const size_t a4x_bytes = moengine::prefill::fp4::token_bytes(T, latent * 2);
    const size_t a4h_bytes = moengine::prefill::fp4::a4_bytes(max_pairs, m.moe_intermediate_size * 2, n_exp);
    const size_t gsh_cnt = moengine::prefill::fp4::scale_count(max_pairs, n_exp);
    ok &= alloc_raw(d_fp4_a4x_, a4x_bytes);
    ok &= alloc_dev(d_fp4_gsx_, static_cast<size_t>(T));
    ok &= alloc_raw(d_fp4_a4h_, a4h_bytes);
    ok &= alloc_dev(d_fp4_gsh_, gsh_cnt);
    ok &= alloc_dev(d_fp4_h_, static_cast<size_t>(max_pairs) * m.moe_intermediate_size);
    ok &= alloc_dev(d_fp4_ids_, static_cast<size_t>(max_pairs));
    ok &= alloc_dev(d_fp4_dst_ids_, static_cast<size_t>(max_pairs));
    ok &= alloc_dev(d_fp4_ids2_, static_cast<size_t>(max_pairs));
    ok &= alloc_dev(d_fp4_dst_ids2_, static_cast<size_t>(max_pairs));
    ok &= alloc_dev(d_cpu_pair_idx_, static_cast<size_t>(max_pairs));
    if (prefill_stage_) {
        for (int b = 0; b < 2; ++b) {
            ok &= alloc_dev(prefill_stage_->d_ids[b], static_cast<size_t>(max_pairs));
            ok &= alloc_dev(prefill_stage_->d_dst_ids[b], static_cast<size_t>(max_pairs));
        }
    }
    if (!ok) {
        free_shared_dev_scratch();
        return false;
    }
    if (!alloc_shared_host_scratch(std::max(T, kSubChunk))) {
        free_shared_dev_scratch();
        return false;
    }
    scratch_cap_ = T;
    return true;
}

bool Hy4Session::ensure_shared_scratch(int T) {
    if (!owns_shared_) return shared_owner_ ? shared_owner_->ensure_shared_scratch(T) : false;
    if (T > kMaxChunk) T = kMaxChunk;
    if (T < kTightScratch) T = kTightScratch;
    if (T <= scratch_cap_) return true;
    if (stream_) cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
    for (Hy4Session* sib : shared_siblings_)
        if (sib->stream_) cudaStreamSynchronize(static_cast<cudaStream_t>(sib->stream_));
    const int old_cap = std::max(kTightScratch, scratch_cap_);
    free_shared_dev_scratch();
    // Pre-lend the exact VRAM shortfall in one shot (strictly respecting --expert-cache-min-gib) so we avoid
    // multi-GiB cudaMalloc/cudaFree retry loops.
    size_t free_b = 0, total_b = 0;
    const size_t need_b = shared_scratch_vram_bytes(T) + static_cast<size_t>(model_.vram_reserve());
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b < need_b) {
        (void) model_.lend_vram_for_kv(static_cast<uint64_t>(need_b - free_b), /*allow_below_min=*/false);
    }
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
        free_b >= shared_scratch_vram_bytes(T) + (T > kBaseScratch ? static_cast<size_t>(model_.vram_reserve()) : 0u)) {
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (alloc_shared_scratch(T)) {
                propagate_shared_scratch();
                return true;
            }
            (void) cudaGetLastError();
            if (attempt == 0) (void) model_.lend_vram_for_kv(256ull << 20, /*allow_below_min=*/false);
        }
    }
    if (!alloc_shared_scratch(old_cap) && !alloc_shared_scratch(kTightScratch)) {
        (void) model_.lend_vram_for_kv(256ull << 20, /*allow_below_min=*/true);
        if (!alloc_shared_scratch(kTightScratch)) {
            moengine::log::error("moengine hy4flash",
                                 "failed to restore shared scratch (%d tokens) after a larger allocation failed",
                                 old_cap);
            propagate_shared_scratch();
            return false;
        }
    }
    propagate_shared_scratch();
    model_.reclaim_vram_from_kv();
    return false;
}

Hy4FetchScratch::~Hy4FetchScratch() {
    if (copy_stream) {
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(copy_stream));  // sync-ok: RAII teardown
    }
    if (release_ev) {
        cudaEventDestroy(static_cast<cudaEvent_t>(release_ev));
        release_ev = nullptr;
    }
    if (copy_ev) {
        cudaEventDestroy(static_cast<cudaEvent_t>(copy_ev));
        copy_ev = nullptr;
    }
    if (copy_stream) {
        cudaStreamDestroy(static_cast<cudaStream_t>(copy_stream));
        copy_stream = nullptr;
    }
    if (buf) {
        cudaFree(buf);
        buf = nullptr;
    }
}

void Hy4Session::release_fetch_scratch() {
    if (!owns_shared_) {
        if (shared_owner_) shared_owner_->release_fetch_scratch();
        return;
    }
    if (!fetch_scratch_) return;
    if (stream_) cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
    for (Hy4Session* sib : shared_siblings_)
        if (sib->stream_) cudaStreamSynchronize(static_cast<cudaStream_t>(sib->stream_));
    fetch_scratch_.reset();
    fetch_scratch_ptr_ = nullptr;
    propagate_shared_scratch();
}

void Hy4Session::shrink_swa_ring_to_base(int64_t cur_pos, bool preserve_live) {
    const Hy4Meta& m = model_.meta();
    const int base_slots = m.sliding_window + kBaseScratch;
    if (m.n_swa_layers <= 0 || swa_ring_slots_ <= base_slots) return;
    invalidate_decode_graphs();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    const uint64_t row_bytes = static_cast<uint64_t>(m.kv_latent_dim()) * 2ull;
    const uint64_t new_bytes = static_cast<uint64_t>(m.n_swa_layers) * static_cast<uint64_t>(base_slots) * row_bytes;
    if (!preserve_live || cur_pos <= 0 || !swa_kv_rings_) {
        if (cu) cudaStreamSynchronize(cu);
        if (swa_kv_rings_) {
            cudaFree(swa_kv_rings_);
            swa_kv_rings_ = nullptr;
        }
        uint16_t* fresh = nullptr;
        if (cudaMalloc(&fresh, new_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) model_.lend_vram_for_kv(new_bytes, /*allow_below_min=*/true);
            if (cudaMalloc(&fresh, new_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                swa_ring_slots_ = 0;
                swa_kv_ring_bytes_ = 0;
                return;
            }
        }
        cudaMemsetAsync(fresh, 0, new_bytes, cu);
        swa_kv_rings_ = fresh;
        swa_ring_slots_ = base_slots;
        swa_kv_ring_bytes_ = new_bytes;
        return;
    }
    uint16_t* fresh = nullptr;
    if (cudaMalloc(&fresh, new_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return;  // keep existing ring intact when VRAM cannot hold temporary copy
    }
    cudaMemsetAsync(fresh, 0, new_bytes, cu);
    const int old_slots = swa_ring_slots_;
    const int64_t p0 = std::max<int64_t>(0, cur_pos - m.sliding_window);
    for (int l = 0; l < m.num_hidden_layers; ++l) {
        const LayerWeights& lw = model_.layers()[static_cast<size_t>(l)];
        if (!lw.is_swa) continue;
        uint16_t* dst_layer = fresh + static_cast<size_t>(lw.swa_idx) * base_slots * m.kv_latent_dim();
        uint16_t* src_layer = swa_kv_rings_ + static_cast<size_t>(lw.swa_idx) * old_slots * m.kv_latent_dim();
        int64_t p = p0;
        while (p < cur_pos) {
            const int64_t run_old = old_slots - (p % old_slots);
            const int64_t run_new = base_slots - (p % base_slots);
            const int64_t len = std::min<int64_t>(cur_pos - p, std::min(run_old, run_new));
            const int64_t old_slot = p % old_slots;
            const int64_t new_slot = p % base_slots;
            cudaMemcpyAsync(dst_layer + static_cast<size_t>(new_slot) * m.kv_latent_dim(),
                            src_layer + static_cast<size_t>(old_slot) * m.kv_latent_dim(),
                            static_cast<size_t>(len) * row_bytes, cudaMemcpyDeviceToDevice, cu);
            p += len;
        }
    }
    cudaStreamSynchronize(cu);
    cudaFree(swa_kv_rings_);
    swa_kv_rings_ = fresh;
    swa_ring_slots_ = base_slots;
    swa_kv_ring_bytes_ = new_bytes;
}

void Hy4Session::shrink_shared_scratch_to_base(bool reclaim_cache, int target_cap) {
    if (!owns_shared_) {
        if (shared_owner_) shared_owner_->shrink_shared_scratch_to_base(reclaim_cache, target_cap);
        return;
    }
    if (target_cap < kTightScratch) target_cap = kTightScratch;
    const bool has_stage = prefill_stage_ptr_ && (prefill_stage_ptr_->d_buf[0] || prefill_stage_ptr_->d_buf[1]);
    const bool cache_lent = model_.expert_cache().active_slots() < model_.expert_cache().max_slots();
    if (scratch_cap_ <= target_cap && !has_stage && (!reclaim_cache || !cache_lent)) return;
    if (scratch_cap_ > target_cap) {
        if (stream_) cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
        for (Hy4Session* sib : shared_siblings_)
            if (sib->stream_) cudaStreamSynchronize(static_cast<cudaStream_t>(sib->stream_));
        free_shared_dev_scratch();
        if (!alloc_shared_scratch(target_cap) && !alloc_shared_scratch(kTightScratch)) {
            (void) model_.lend_vram_for_kv(256ull << 20, /*allow_below_min=*/true);
            if (!alloc_shared_scratch(kTightScratch)) {
                moengine::log::error("moengine hy4flash", "failed to restore base shared scratch after prompt");
            }
        }
        propagate_shared_scratch();
    }
    release_prefill_stage(/*reclaim_kv=*/false);
    if (reclaim_cache) model_.reclaim_vram_from_kv();
}

void Hy4Session::free_idx_scores_scratch() {
    if (!owns_shared_) {
        if (shared_owner_) shared_owner_->free_idx_scores_scratch();
        return;
    }
    if (!d_idx_scores_) return;
    invalidate_all_decode_graphs();
    cudaFree(d_idx_scores_);
    d_idx_scores_ = nullptr;
    idx_scores_groups_ = 0;
    idx_scores_cap_tokens_ = 0;
    propagate_shared_scratch();
}

model::Result Hy4Session::ensure_idx_scores_scratch(int64_t max_end) {
    if (!owns_shared_) {
        return shared_owner_ ? shared_owner_->ensure_idx_scores_scratch(max_end)
                             : model::Result{model::Status::Error, "hy4flash: missing shared scratch owner"};
    }
    const Hy4Meta& m = model_.meta();
    if (max_end <= m.index_topk) return {};
    const int64_t need_grp = (max_end + 3) / 4;
    if (need_grp <= idx_scores_groups_ && idx_scores_cap_tokens_ >= kIdxScoreTile && d_idx_scores_ != nullptr) {
        return {};
    }
    invalidate_all_decode_graphs();
    if (d_idx_scores_) {
        cudaFree(d_idx_scores_);
        d_idx_scores_ = nullptr;
        idx_scores_groups_ = 0;
        idx_scores_cap_tokens_ = 0;
    }
    const int64_t alloc_grp =
        std::min<int64_t>((max_ctx_ + 3) / 4, std::max<int64_t>(need_grp, idx_scores_groups_ * 2));
    const size_t bytes = static_cast<size_t>(kIdxScoreTile) * static_cast<size_t>(alloc_grp) * sizeof(float);
    if (cudaMalloc(&d_idx_scores_, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) model_.lend_vram_for_kv(static_cast<uint64_t>(bytes), /*allow_below_min=*/true);
        if (cudaMalloc(&d_idx_scores_, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            d_idx_scores_ = nullptr;
            idx_scores_groups_ = 0;
            idx_scores_cap_tokens_ = 0;
            propagate_shared_scratch();
            return {model::Status::Refused, "hy4flash: out of VRAM for compressed indexer score scratch"};
        }
    }
    idx_scores_groups_ = alloc_grp;
    idx_scores_cap_tokens_ = kIdxScoreTile;
    propagate_shared_scratch();
    return {};
}

bool Hy4Session::ensure_session_chunk(int T, int64_t cur_pos) {
    if (T > kMaxChunk) T = kMaxChunk;
    const Hy4Meta& m = model_.meta();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    // Sparse layers' tail scratch: keep the 4 raw tail rows, grow the contiguous cur_norm_k scratch to T rows.
    if (T > sparse_tail_cap_) {
        invalidate_decode_graphs();
        for (size_t si = 0; si < sparse_raw_k_tail_.size(); ++si) {
            uint16_t* old = sparse_raw_k_tail_[si];
            uint16_t* grown = nullptr;
            if (cudaMalloc(&grown, static_cast<size_t>(4 + T) * 128 * sizeof(uint16_t)) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (old) {
                cudaMemcpy(grown, old, 4 * 128 * sizeof(uint16_t), cudaMemcpyDeviceToDevice);  // sync-ok: rare prompt-start tail-scratch growth
                cudaFree(old);
            }
            sparse_raw_k_tail_[si] = grown;
        }
    }
    // SWA rings: grow to sliding_window + T slots and remap the live window rows to the new modulus.
    if (m.n_swa_layers > 0 && swa_ring_slots_ < m.sliding_window + T) {
        const int old_slots = swa_ring_slots_;
        const int new_slots = m.sliding_window + T;
        const uint64_t row_bytes = static_cast<uint64_t>(m.kv_latent_dim()) * 2ull;
        const uint64_t new_bytes = static_cast<uint64_t>(m.n_swa_layers) * new_slots * row_bytes;
        if (T > kBaseScratch) {
            size_t free_b = 0, total_b = 0;
            const uint64_t need_headroom = new_bytes + model_.vram_reserve();
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
            if (free_b < need_headroom) {
                (void) model_.lend_vram_for_kv(need_headroom - free_b, /*allow_below_min=*/false);
                if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < need_headroom) {
                    return false;
                }
            }
        }
        invalidate_decode_graphs();
        uint16_t* fresh = nullptr;
        if (cudaMalloc(&fresh, new_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        cudaMemsetAsync(fresh, 0, new_bytes, cu);
        if (swa_kv_rings_ && old_slots > 0 && cur_pos > 0) {
            const int64_t p0 = std::max<int64_t>(0, cur_pos - m.sliding_window);
            for (int l = 0; l < m.num_hidden_layers; ++l) {
                const LayerWeights& lw = model_.layers()[static_cast<size_t>(l)];
                if (!lw.is_swa) continue;
                uint16_t* dst_layer = fresh + static_cast<size_t>(lw.swa_idx) * new_slots * m.kv_latent_dim();
                uint16_t* src_layer = swa_kv_rings_ + static_cast<size_t>(lw.swa_idx) * old_slots * m.kv_latent_dim();
                int64_t p = p0;
                while (p < cur_pos) {
                    const int64_t run_old = old_slots - (p % old_slots);
                    const int64_t run_new = new_slots - (p % new_slots);
                    const int64_t len = std::min<int64_t>(cur_pos - p, std::min(run_old, run_new));
                    const int64_t old_slot = p % old_slots;
                    const int64_t new_slot = p % new_slots;
                    cudaMemcpyAsync(dst_layer + static_cast<size_t>(new_slot) * m.kv_latent_dim(),
                                    src_layer + static_cast<size_t>(old_slot) * m.kv_latent_dim(),
                                    static_cast<size_t>(len) * row_bytes, cudaMemcpyDeviceToDevice, cu);
                    p += len;
                }
            }
            cudaStreamSynchronize(cu);
        }
        if (swa_kv_rings_) cudaFree(swa_kv_rings_);
        swa_kv_rings_ = fresh;
        swa_ring_slots_ = new_slots;
        swa_kv_ring_bytes_ = new_bytes;
    }
    if (T > sparse_tail_cap_) {
        cudaStreamSynchronize(cu);
        sparse_tail_cap_ = T;
    }
    return true;
}

model::Result Hy4Session::init(Hy4Session* shared_owner) {
    const Hy4Meta& m = model_.meta();
    engram_state_.reset(m.engram_pad_id);

    cudaStream_t cu = nullptr;
    if (cudaStreamCreate(&cu) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: cudaStreamCreate failed"};
    }
    stream_ = cu;

    cublasHandle_t cb = nullptr;
    if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS || cublasSetStream(cb, cu) != CUBLAS_STATUS_SUCCESS) {
        return {model::Status::Error, "hy4flash: cublasCreate failed"};
    }
    cublas_ = cb;

    // Allocate per-session ElasticArray KV pools for 12 Sparse layers + fixed 512-token rings for 30 SWA layers.
    sparse_kv_.resize(static_cast<size_t>(m.n_sparse_layers));
    sparse_idx_k_.resize(static_cast<size_t>(m.n_sparse_layers));
    sparse_raw_k_tail_.assign(static_cast<size_t>(m.n_sparse_layers), nullptr);
    sparse_tail_pos3_.assign(static_cast<size_t>(m.n_sparse_layers), nullptr);

    const uint64_t kv_row_bytes = static_cast<uint64_t>(m.kv_latent_dim()) * 2ull;  // 576 * 2 = 1152 B/tok
    const uint64_t max_groups = static_cast<uint64_t>((max_ctx_ + 3) / 4);
    const uint64_t idx_row_bytes = static_cast<uint64_t>(m.index_head_dim) * 2ull;  // 128 * 2 = 256 B/group
    std::string err;
    for (int si = 0; si < m.n_sparse_layers; ++si) {
        if (!sparse_kv_[static_cast<size_t>(si)].open(static_cast<uint64_t>(max_ctx_) * kv_row_bytes, err, 2)) {
            return {model::Status::Error, "hy4flash: sparse KV open failed: " + err};
        }
        if (!sparse_idx_k_[static_cast<size_t>(si)].open(std::max<uint64_t>(1, max_groups) * idx_row_bytes, err, 1)) {
            return {model::Status::Error, "hy4flash: sparse idx_k open failed: " + err};
        }
        if (cudaMalloc(&sparse_raw_k_tail_[static_cast<size_t>(si)],
                       static_cast<size_t>(4 + kSubChunk) * 128 * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&sparse_tail_pos3_[static_cast<size_t>(si)], 4 * 3 * sizeof(int32_t)) != cudaSuccess) {
            return {model::Status::Error, "hy4flash: cudaMalloc sparse tail scratch failed"};
        }
        cudaMemsetAsync(sparse_raw_k_tail_[static_cast<size_t>(si)], 0,
                        static_cast<size_t>(4 + kSubChunk) * 128 * sizeof(uint16_t), cu);
        cudaMemsetAsync(sparse_tail_pos3_[static_cast<size_t>(si)], 0, 4 * 3 * sizeof(int32_t), cu);
    }

    if (m.n_swa_layers > 0) {
        const uint64_t swa_ring_slots = static_cast<uint64_t>(m.sliding_window + kBaseScratch);
        swa_ring_slots_ = m.sliding_window + kBaseScratch;
        swa_kv_ring_bytes_ = static_cast<uint64_t>(m.n_swa_layers) * swa_ring_slots * kv_row_bytes;
        if (cudaMalloc(&swa_kv_rings_, swa_kv_ring_bytes_) != cudaSuccess) {
            return {model::Status::Error, "hy4flash: cudaMalloc SWA KV rings failed"};
        }
        cudaMemsetAsync(swa_kv_rings_, 0, swa_kv_ring_bytes_, cu);
    }

    if (cudaMalloc(&d_win_pos3_, static_cast<size_t>(kMaxBatchRows) * 3 * sizeof(int32_t)) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: cudaMalloc M-RoPE window scratch failed"};
    }

    if (model_.dfly_enabled()) {
        const DflyWeights& df = model_.dfly();
        dfly_win_ = df.block_size;
        dfly_num_drafts_ = df.num_drafts;
        dfly_topk_ = df.draft_index_topk;
        dfly_planes_ = static_cast<int>(df.producer_layers.size());
        producer_plane_of_layer_.assign(static_cast<size_t>(m.num_hidden_layers), -1);
        for (size_t pl = 0; pl < df.producer_layers.size(); ++pl)
            producer_plane_of_layer_[static_cast<size_t>(df.producer_layers[pl])] = static_cast<int>(pl);
        const size_t W = static_cast<size_t>(dfly_win_);
        const size_t H = static_cast<size_t>(m.hidden_size);
        const size_t V = static_cast<size_t>(m.vocab_size);
        auto df_alloc = [&](auto& ptr, size_t count) -> bool {
            return cudaMalloc(&ptr, count * sizeof(*ptr)) == cudaSuccess;
        };
        bool ok = true;
        ok &= df_alloc(d_df_h_, W * H);
        ok &= df_alloc(d_df_cat_, 2 * H);
        ok &= df_alloc(d_df_fused_, H);
        ok &= df_alloc(d_df_enorm_, H);
        ok &= df_alloc(d_df_hnorm_, H);
        ok &= df_alloc(d_df_emb_, H);
        ok &= df_alloc(d_df_hn_, H);
        ok &= df_alloc(d_df_en_, H);
        ok &= df_alloc(d_df_act_, static_cast<size_t>(df.lc_intermediate));
        ok &= df_alloc(d_df_low_, static_cast<size_t>(df.lc_rank));
        ok &= df_alloc(d_df_delta_, V);
        ok &= df_alloc(d_df_logits_, static_cast<size_t>(df.num_drafts) * V);
        ok &= df_alloc(d_df_tokens_, W);
        ok &= df_alloc(d_df_drafts_, static_cast<size_t>(df.num_drafts));
        ok &= df_alloc(d_df_conf_, static_cast<size_t>(df.num_drafts));
        ok &= df_alloc(d_df_rows_, df.layers.size() * W * static_cast<size_t>(dfly_topk_));
        ok &= df_alloc(d_df_counts_, df.layers.size() * W);
        ok &= df_alloc(d_cap_hidden_, static_cast<size_t>(kMaxBatchRows) * H);
        ok &= df_alloc(d_cap_topk_, static_cast<size_t>(dfly_planes_) * kMaxBatchRows * static_cast<size_t>(m.index_topk));
        ok &= df_alloc(d_cap_topk_cnt_, static_cast<size_t>(dfly_planes_) * kMaxBatchRows);
        ok &= df_alloc(d_pre_tail_, static_cast<size_t>(m.n_sparse_layers) * 4 * 128);
        ok &= df_alloc(d_pre_pos3_, static_cast<size_t>(m.n_sparse_layers) * 4 * 3);
        ok &= df_alloc(d_win_norm_k_, static_cast<size_t>(m.n_sparse_layers) * kMaxBatchRows * 128);
        win_tokens_.assign(kMaxBatchRows, 0);
        if (!ok) {
            return {model::Status::Error, "hy4flash: failed allocating DFly draft scratch buffers"};
        }
    }

    if (shared_owner != nullptr) {
        owns_shared_ = false;
        shared_owner_ = shared_owner;
        shared_owner->shared_siblings_.push_back(this);
        propagate_shared_from(shared_owner);
        return {};
    }

    owns_shared_ = true;
    shared_owner_ = this;
    auto alloc_dev = [&](auto*& p, size_t count) -> bool {
        return cudaMalloc(&p, count * sizeof(*p)) == cudaSuccess;
    };
    auto alloc_host = [&](auto*& p, size_t count) -> bool {
        return cudaMallocHost(&p, count * sizeof(*p)) == cudaSuccess;
    };

    bool ok = true;
    // Fixed per-model scratch (T-independent): MLA split-K workspace and the 16-column padded GEMM buffers used to
    // make verify windows bit-identical to single-row decode.
    const int max_heads_fixed = std::max(m.num_attention_heads, m.swa_num_attention_heads);
    ok &= alloc_dev(d_mla_splitk_, hy4_mla_splitk_workspace_floats(16, max_heads_fixed, m.kv_lora_rank));
    ok &= alloc_dev(d_gemm_act_pad_, static_cast<size_t>(max_heads_fixed) * 16 * m.kv_lora_rank);
    ok &= alloc_dev(d_gemm_c_pad_, static_cast<size_t>(max_heads_fixed) * 16 * m.kv_lora_rank);

    // Fixed GPU NVFP4 metadata workspaces (T-dependent activation planes are allocated by alloc_shared_scratch).
    const int n_exp = std::max(1, m.n_routed_experts);
    ok &= alloc_dev(d_fp4_bounds_, static_cast<size_t>(n_exp) + 1);
    ok &= alloc_dev(d_fp4_tile_off_, static_cast<size_t>(n_exp) + 1);
    ok &= alloc_dev(d_fp4_blk_off_, static_cast<size_t>(n_exp) + 1);
    ok &= alloc_dev(d_fp4_blobs_, n_exp);
    ok &= alloc_dev(d_fp4_bounds2_, static_cast<size_t>(n_exp) + 1);
    ok &= alloc_dev(d_fp4_tile2_, static_cast<size_t>(n_exp) + 1);
    ok &= alloc_dev(d_fp4_blk2_, static_cast<size_t>(n_exp) + 1);
    ok &= alloc_dev(d_fp4_blobs2_, n_exp);

    ok &= alloc_dev(d_logits_, static_cast<size_t>(kMaxBatchRows) * m.vocab_size);
    ok &= alloc_dev(d_sample_out_, kMaxBatchRows);
    ok &= alloc_host(h_sample_out_, kMaxBatchRows);
    ok &= alloc_dev(d_logprob_picks_, kMaxBatchRows);
    ok &= alloc_dev(d_logprob_out_, static_cast<size_t>(kMaxBatchRows) * moengine::kernels::kLogprobStride);

    ok &= alloc_host(h_gpu_blobs_, static_cast<size_t>(n_exp));
    ok &= alloc_host(h_gpu_bounds_, static_cast<size_t>(n_exp) + 1);
    ok &= alloc_host(h_gpu_blobs2_, static_cast<size_t>(n_exp));
    ok &= alloc_host(h_gpu_bounds2_, static_cast<size_t>(n_exp) + 1);

    // Mapped pinned doorbell + device-side decode position/window staging for CUDA Graph decode.
    if (cudaHostAlloc(&h_doorbell_, sizeof(kernels::Hy4Doorbell), cudaHostAllocMapped) == cudaSuccess) {
        std::memset(h_doorbell_, 0, sizeof(kernels::Hy4Doorbell));
        if (cudaHostGetDevicePointer(&d_doorbell_, h_doorbell_, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaFreeHost(h_doorbell_);
            h_doorbell_ = nullptr;
            d_doorbell_ = nullptr;
        }
    } else {
        (void) cudaGetLastError();
        h_doorbell_ = nullptr;
        d_doorbell_ = nullptr;
    }
    ok &= alloc_host(h_pos_, 1);
    ok &= alloc_dev(d_pos_, 1);
    ok &= alloc_host(h_rope_pos_, 1);
    ok &= alloc_dev(d_rope_pos_, 1);
    ok &= alloc_host(h_win_id_, 1);
    ok &= alloc_dev(d_win_id_, 1);

    // Engram geometry validation (the T-dependent Engram buffers are allocated by alloc_shared_scratch).
    const auto& eg_tbl = model_.engram_tables();
    const int n_eg_layers = eg_tbl.num_layers();
    const int meta_eg_heads = std::max(0, m.engram_max_ngram_size - 1) * std::max(0, m.engram_n_head_per_ngram);
    const int n_eg_heads = std::max(meta_eg_heads, eg_tbl.total_heads());
    const int eg_head_dim = std::max(std::max(0, m.engram_head_dim), eg_tbl.head_dim());
    if (n_eg_layers > 0 && (n_eg_heads <= 0 || eg_head_dim <= 0)) {
        return {model::Status::Error, "hy4flash: invalid Engram head geometry"};
    }
    if (n_eg_layers > 0) {
        engram_db_raw_elems_ = static_cast<size_t>(kDoorbellMaxT) * static_cast<size_t>(n_eg_heads) *
                               static_cast<size_t>(eg_head_dim);
        ok &= alloc_dev(d_engram_raw_db_, static_cast<size_t>(n_eg_layers) * engram_db_raw_elems_);
        ok &= alloc_dev(d_engram_mask_db_, static_cast<size_t>(n_eg_layers) * static_cast<size_t>(kDoorbellMaxT));
    }

    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
        d2h_ev_ = ev;
    } else {
        ok = false;
    }

    h2d_sync_ = std::make_unique<Hy4SharedH2dSync>();
    h2d_sync_ptr_ = h2d_sync_.get();
    {
        cudaEvent_t ev_in = nullptr;
        if (cudaEventCreateWithFlags(&ev_in, cudaEventDisableTiming) == cudaSuccess) {
            h2d_sync_->inputs_ev = ev_in;
        } else {
            ok = false;
        }
        h2d_sync_->engram_ev.assign(static_cast<size_t>(std::max(0, n_eg_layers)), nullptr);
        h2d_sync_->engram_recorded.assign(static_cast<size_t>(std::max(0, n_eg_layers)), false);
        for (int ei = 0; ei < n_eg_layers; ++ei) {
            cudaEvent_t ev_eg = nullptr;
            if (cudaEventCreateWithFlags(&ev_eg, cudaEventDisableTiming) == cudaSuccess) {
                h2d_sync_->engram_ev[static_cast<size_t>(ei)] = ev_eg;
            } else {
                ok = false;
            }
        }
    }

    if (m.n_moe_layers > 0) {
        prefill_stage_ = std::make_unique<Hy4PrefillStage>();
        prefill_stage_ptr_ = prefill_stage_.get();
        cudaStream_t pcs = nullptr;
        if (cudaStreamCreateWithFlags(&pcs, cudaStreamNonBlocking) == cudaSuccess) {
            prefill_stage_->copy_stream = pcs;
        } else {
            ok = false;
        }
        for (int b = 0; b < 2; ++b) {
            cudaEvent_t ev_copy = nullptr;
            cudaEvent_t ev_comp = nullptr;
            if (cudaEventCreateWithFlags(&ev_copy, cudaEventDisableTiming) == cudaSuccess) {
                prefill_stage_->copy_done[b] = ev_copy;
            } else {
                ok = false;
            }
            if (cudaEventCreateWithFlags(&ev_comp, cudaEventDisableTiming) == cudaSuccess) {
                prefill_stage_->compute_done[b] = ev_comp;
            } else {
                ok = false;
            }
            ok &= alloc_host(prefill_stage_->h_bounds[b], static_cast<size_t>(Hy4PrefillStage::kDefaultBatch) + 1);
            ok &= alloc_host(prefill_stage_->h_blobs[b], static_cast<size_t>(Hy4PrefillStage::kDefaultBatch));
            ok &= alloc_dev(prefill_stage_->d_bounds[b], static_cast<size_t>(Hy4PrefillStage::kDefaultBatch) + 1);
            ok &= alloc_dev(prefill_stage_->d_blobs[b], static_cast<size_t>(Hy4PrefillStage::kDefaultBatch));
        }
        prefill_stage_->active_scratch.reserve(static_cast<size_t>(n_exp));
    }

    // Non-evicting PCIe fetch scratch for decode misses: a small arena of whole expert blobs on the card. Sized
    // before the expert cache so the attach cache budget accounts for it; a failed allocation just disables fetches.
    if (m.n_moe_layers > 0 && model_.host_expert_blob_bytes() > 0) {
        fetch_scratch_ = std::make_unique<Hy4FetchScratch>();
        Hy4FetchScratch& fs = *fetch_scratch_;
        fs.slot_bytes = (model_.host_expert_blob_bytes() + 255ull) & ~255ull;
        cudaStream_t fcs = nullptr;
        if (cudaStreamCreateWithFlags(&fcs, cudaStreamNonBlocking) == cudaSuccess) fs.copy_stream = fcs;
        cudaEvent_t fev = nullptr, rev = nullptr;
        if (cudaEventCreateWithFlags(&fev, cudaEventDisableTiming) == cudaSuccess) fs.copy_ev = fev;
        if (cudaEventCreateWithFlags(&rev, cudaEventDisableTiming) == cudaSuccess) fs.release_ev = rev;
        if (fs.copy_stream && fs.copy_ev && fs.release_ev) {
            for (int want = Hy4FetchScratch::kSlots; want >= 8; want /= 2) {
                const uint64_t bytes = static_cast<uint64_t>(want) * fs.slot_bytes;
                if (cudaMalloc(&fs.buf, bytes) == cudaSuccess) {
                    fs.slots = want;
                    break;
                }
                (void) cudaGetLastError();
                fs.buf = nullptr;
            }
        }
        if (fs.slots > 0) {
            fetch_scratch_ptr_ = fetch_scratch_.get();
        } else {
            fetch_scratch_.reset();
            fetch_scratch_ptr_ = nullptr;
        }
    }

    if (!ok) {
        return {model::Status::Error, "hy4flash: failed allocating fixed session scratch buffers"};
    }

    if (m.n_moe_layers > 0) {
        cpu_pool_ = std::make_unique<moengine::kernels::cpu::ExpertPool>(model_.pool_workers(), model_.pool_affinity());
        cpu_pool_ptr_ = cpu_pool_.get();
        moe_scratch_ = std::make_unique<Hy4MoeScratch>();
        moe_scratch_ptr_ = moe_scratch_.get();
        moe_scratch_ptr_->exp_counts.resize(static_cast<size_t>(n_exp), 0);
        moe_scratch_ptr_->eid_to_cpu.resize(static_cast<size_t>(n_exp), -1);
        moe_scratch_ptr_->eid_to_gpu.resize(static_cast<size_t>(n_exp), -1);
        moe_scratch_ptr_->cpu_jobs.reserve(static_cast<size_t>(n_exp));
        moe_scratch_ptr_->gpu_eids.reserve(static_cast<size_t>(n_exp));
        moe_scratch_ptr_->gpu_tok_lists.resize(static_cast<size_t>(n_exp));
        moe_scratch_ptr_->gpu_pair_lists.resize(static_cast<size_t>(n_exp));
        moe_scratch_ptr_->promo_candidates.reserve(static_cast<size_t>(n_exp));
        moe_scratch_ptr_->doorbell_cpu_slots.resize(
            static_cast<size_t>(kernels::kHy4DoorbellMaxPairs) *
            static_cast<size_t>(std::max(1, m.routed_expert_hidden_size)));
    }
    if (!alloc_shared_scratch(kBaseScratch)) {
        free_shared_scratch();
        return {model::Status::Error,
                "hy4flash: failed allocating shared scratch buffers (out of VRAM for base workspaces)"};
    }
    return {};
}


}  // namespace moengine::models::hy4flash
