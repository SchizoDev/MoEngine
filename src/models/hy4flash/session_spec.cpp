// src/models/hy4flash/session_spec.cpp - Hy4Session DFly2.1 speculative drafting and verification.
#include "models/hy4flash/session_internal.hpp"
#include <algorithm>

namespace moengine::models::hy4flash {

void Hy4Session::dfly_snapshot_window(const SegSpec& seg, void* stream) {
    win_pos_ = seg.pos;
    win_mrope_base_ = mrope_pos_;
    win_T_ = seg.n_tokens;
    if (seg.n_tokens > 0 && seg.tokens) {
        const size_t n_copy = std::min(static_cast<size_t>(seg.n_tokens), win_tokens_.size());
        std::memcpy(win_tokens_.data(), seg.tokens, n_copy * sizeof(int32_t));
        win_T_ = static_cast<int>(n_copy);
    }
    engram_pre_ = engram_state_;
    cap_valid_ = false;
    if (!d_pre_tail_) return;
    cudaStream_t cu = static_cast<cudaStream_t>(stream);
    const Hy4Meta& m = model_.meta();
    for (int si = 0; si < m.n_sparse_layers; ++si) {
        if (cudaMemcpyAsync(d_pre_tail_ + static_cast<size_t>(si) * 4 * 128, sparse_raw_k_tail_[static_cast<size_t>(si)],
                            4 * 128 * sizeof(uint16_t), cudaMemcpyDeviceToDevice, cu) != cudaSuccess && cuda_err_.empty()) {
            cuda_err_ = "hy4flash: dfly_snapshot_window raw_k_tail D2D copy failed";
        }
        if (cudaMemcpyAsync(d_pre_pos3_ + static_cast<size_t>(si) * 4 * 3, sparse_tail_pos3_[static_cast<size_t>(si)],
                            4 * 3 * sizeof(int32_t), cudaMemcpyDeviceToDevice, cu) != cudaSuccess && cuda_err_.empty()) {
            cuda_err_ = "hy4flash: dfly_snapshot_window pos3 D2D copy failed";
        }
    }
    win_snap_valid_ = true;
}

model::Result Hy4Session::decode_kept(ModelSession* const* sessions, const int* kept, int n) {
    const bool dfly = model_.dfly_enabled();
    const Hy4Meta& m = model_.meta();
    const int pad = m.engram_pad_id;
    for (int i = 0; i < n; ++i) {
        Hy4Session* s = static_cast<Hy4Session*>(sessions[i]);
        if (!s) continue;
        const int keep = std::max(0, kept[i]);
        s->mrope_pos_ = s->win_mrope_base_ + keep;
        if (!dfly) continue;
        if (s->win_snap_valid_ && s->d_pre_tail_) {
            cudaStream_t cu = static_cast<cudaStream_t>(s->stream_);
            for (int si = 0; si < m.n_sparse_layers; ++si) {
                hy4_indexpool_restore_tail(
                    s->d_pre_tail_ + static_cast<size_t>(si) * 4 * 128,
                    s->d_pre_pos3_ + static_cast<size_t>(si) * 4 * 3,
                    s->d_win_norm_k_ + static_cast<size_t>(si) * kMaxBatchRows * 128,
                    s->d_win_pos3_,
                    s->sparse_raw_k_tail_[static_cast<size_t>(si)],
                    s->sparse_tail_pos3_[static_cast<size_t>(si)],
                    static_cast<int>(s->win_pos_), keep, cu);
            }
            if (cudaStreamSynchronize(cu) != cudaSuccess) {
                s->engram_state_ = s->engram_pre_;
                s->win_snap_valid_ = false;
                s->have_anchor_ = false;
                return {model::Status::Error, "hy4flash: decode_kept stream synchronize failed"};
            }
        }
        // Engram token history: rewind to the window start and advance only the kept tokens.
        s->engram_state_ = s->engram_pre_;
        const int use = std::min(std::max(0, keep), s->win_T_);
        if (use > 0) s->engram_state_.advance(s->win_tokens_.data(), use, s->win_pos_ + use, pad);
        s->kv_backed_tokens_ = std::min<int64_t>(s->kv_backed_tokens_, std::max<int64_t>(0, s->win_pos_ + keep));
        s->anchor_row_ = keep > 0 ? std::min(keep - 1, kMaxBatchRows - 1) : 0;
        s->have_anchor_ = keep > 0 && s->cap_valid_;
        s->win_snap_valid_ = false;
    }
    return {};
}

model::Result Hy4Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    n_drafts_ = 0;
    if (!model_.dfly_enabled()) return {model::Status::NotImplemented, "hy4flash: DFly drafter is not loaded"};
    if (!have_anchor_ || !d_cap_hidden_ || !d_cap_topk_) return {};
    const Hy4Meta& m = model_.meta();
    const DflyWeights& df = model_.dfly();
    const int W = df.block_size;
    const int Q = (n == 0) ? df.num_drafts : std::min(df.num_drafts, n);
    if (Q <= 0) return {};
    if (W <= 0 || W > kSubChunk) {
        return {model::Status::Error, "hy4flash: draft block_size out of range"};
    }
    if (pos < 0 || pos + W > max_ctx_) return {};
    if (model::Result r = ensure_kv_capacity(pos + W); !r.ok()) {
        if (r.status == model::Status::Refused) return {};
        return r;
    }
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    const int max_k = df.draft_index_topk;
    for (size_t i = 0; i < df.layers.size(); ++i) {
        const int plane = df.layer_plane[i];
        const int32_t* topk_row =
            d_cap_topk_ + (static_cast<size_t>(plane) * kMaxBatchRows + anchor_row_) * m.index_topk;
        const int32_t* cnt_ptr = d_cap_topk_cnt_ + static_cast<size_t>(plane) * kMaxBatchRows + anchor_row_;
        hy4_dfly_build_sparse_indices(topk_row, cnt_ptr,
                                      d_df_rows_ + i * static_cast<size_t>(W) * max_k,
                                      d_df_counts_ + i * static_cast<size_t>(W),
                                      W, static_cast<int>(pos), max_k, cu);
    }
    if (h2d_sync_ptr_ && h2d_sync_ptr_->inputs_recorded && h2d_sync_ptr_->inputs_ev) {
        cudaEventSynchronize(static_cast<cudaEvent_t>(h2d_sync_ptr_->inputs_ev));  // sync-ok: guard pinned input reuse
        h2d_sync_ptr_->inputs_recorded = false;
    }
    {
        const int32_t base = static_cast<int32_t>(mrope_pos_);
        for (int j = 0; j < W; ++j) {
            h_mrope_pos_[static_cast<size_t>(j) * 3 + 0] = base + j;
            h_mrope_pos_[static_cast<size_t>(j) * 3 + 1] = base + j;
            h_mrope_pos_[static_cast<size_t>(j) * 3 + 2] = base + j;
        }
    }
    if (d_mrope_pos_)
        cudaMemcpyAsync(d_mrope_pos_, h_mrope_pos_, static_cast<size_t>(W) * 3 * sizeof(int32_t),
                        cudaMemcpyHostToDevice, cu);
    h_flat_tokens_[0] = anchor;
    for (int j = 1; j < W; ++j) h_flat_tokens_[j] = df.mask_token_id;
    cudaMemcpyAsync(d_df_tokens_, h_flat_tokens_, static_cast<size_t>(W) * sizeof(int32_t), cudaMemcpyHostToDevice, cu);
    if (h2d_sync_ptr_ && h2d_sync_ptr_->inputs_ev) {
        cudaEventRecord(static_cast<cudaEvent_t>(h2d_sync_ptr_->inputs_ev), cu);
        h2d_sync_ptr_->inputs_recorded = true;
    }
    const int H = m.hidden_size;
    const int V = m.vocab_size;
    const int nh = m.num_attention_heads;
    const float eps = df.rms_norm_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(m.qk_head_dim()));
    hy4_embed_gather_f32(model_.embed_tokens(), d_df_tokens_, d_df_h_, W, H, V, cu);
    // mtp_fusion (fuse012): fused = eh_proj(cat(enorm(anchor_embed), hnorm(target_hidden)))
    hy4_rms_norm_bf16w(d_df_h_, df.enorm, d_df_enorm_, 1, H, eps, cu);
    const float* anchor_hidden = d_cap_hidden_ + static_cast<size_t>(anchor_row_) * H;
    hy4_rms_norm_bf16w(anchor_hidden, df.hnorm, d_df_hnorm_, 1, H, eps, cu);
    cudaMemcpyAsync(d_df_cat_, d_df_enorm_, static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, cu);
    cudaMemcpyAsync(d_df_cat_ + H, d_df_hnorm_, static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, cu);
    bf16_linear(d_df_cat_, df.eh_proj, d_df_fused_, 1);
    hy4_dfly_fuse012(d_df_h_, d_df_fused_, df.gate, df.gate1, df.gate2, W, H, cu);
    for (size_t li = 0; li < df.layers.size(); ++li) {
        const DflyLayerWeights& dl = df.layers[li];
        const int si = dl.target_sparse_idx;
        uint16_t* kv_cache = reinterpret_cast<uint16_t*>(sparse_kv_[static_cast<size_t>(si)].data());
        hy4_rms_norm_bf16w(d_df_h_, dl.input_norm, d_normed_, W, H, eps, cu);
        bf16_linear(d_normed_, dl.attn.q_a_proj, d_q_a_, W);
        hy4_rms_norm_bf16w(d_q_a_, dl.attn.q_a_norm, d_q_a_, W, m.q_lora_rank, eps, cu);
        bf16_linear(d_q_a_, dl.attn.q_b_proj, d_q_b_, W);
        bf16_linear(d_normed_, dl.attn.kv_a_proj, d_kv_a_, W);
        bf16_linear(d_normed_, dl.attn.linear_gate, d_attn_gate_, W);
        hy4_mla_prep_and_kv_write(d_q_b_, d_kv_a_, dl.attn.kv_a_norm, d_q_nope_, d_q_rot_, kv_cache, d_mrope_pos_, W,
                                  static_cast<int>(pos), 0, nh, m.kv_lora_rank, m.qk_nope_head_dim,
                                  m.qk_rope_head_dim, eps, static_cast<float>(m.rope_theta_sparse),
                                  m.mrope_section[0], m.mrope_section[1], m.mrope_section[2], cu, W, 0);
        const int64_t kv_b_head_stride =
            static_cast<int64_t>(m.qk_nope_head_dim + m.v_head_dim) * m.kv_lora_rank;
        const uint16_t* wv_base = dl.attn.kv_b_proj.data + static_cast<int64_t>(m.qk_nope_head_dim) * m.kv_lora_rank;
        bf16_strided_batched(d_q_nope_, false, dl.attn.kv_b_proj.data, false, kv_b_head_stride, d_q_abs_,
                             m.kv_lora_rank, W, m.qk_nope_head_dim, nh);
        hy4_mla_pack_query(d_q_abs_, d_q_rot_, d_query_, W, nh, m.kv_lora_rank, m.qk_rope_head_dim, cu);
        hy4_mla_attend(d_query_, kv_cache, dl.attn.sinks,
                       d_df_rows_ + li * static_cast<size_t>(W) * df.draft_index_topk,
                       d_df_counts_ + li * static_cast<size_t>(W), d_attn_latent_, d_mla_splitk_, W,
                       static_cast<int>(pos), 0, 0, nh, m.kv_lora_rank, m.qk_rope_head_dim, df.draft_index_topk,
                       attn_scale, cu);
        bf16_strided_batched(d_attn_latent_, false, wv_base, true, kv_b_head_stride, d_attn_v_, m.v_head_dim, W,
                             m.kv_lora_rank, nh);
        hy4_mla_gate_mul(d_attn_v_, d_attn_gate_, d_attn_gated_, W, nh, m.v_head_dim, cu);
        bf16_linear(d_attn_gated_, dl.attn.o_proj, d_sub_out_, W);
        hy4_rms_norm_bf16w(d_sub_out_, dl.attn.post_proj_norm, d_sub_out_, W, H, eps, cu);
        hy4_add_f32(d_df_h_, d_sub_out_, d_df_h_, static_cast<int64_t>(W) * H, cu);
        hy4_rms_norm_bf16w(d_df_h_, dl.post_attn_norm, d_normed_, W, H, eps, cu);
        bf16_linear(d_normed_, dl.mlp.gate_proj, d_dense_gate_, W);
        bf16_linear(d_normed_, dl.mlp.up_proj, d_dense_up_, W);
        hy4_swiglu_unclamped(d_dense_gate_, d_dense_up_, d_dense_h_, W, df.intermediate_size, cu);
        bf16_linear(d_dense_h_, dl.mlp.down_proj, d_sub_out_, W);
        hy4_add_f32(d_df_h_, d_sub_out_, d_df_h_, static_cast<int64_t>(W) * H, cu);
    }
    hy4_rms_norm_bf16w(d_df_h_, df.final_norm, d_df_h_, W, H, eps, cu);
    // Proposal chain: base lm_head(hidden[0..Q-1]) + slot logit corrections; drafts are argmax.
    bf16_linear(d_df_h_, model_.lm_head(), d_df_logits_, Q);
    const int R = df.lc_rank;
    const int I = df.lc_intermediate;
    for (int s = 0; s < Q; ++s) {
        const float* h_s = d_df_h_ + static_cast<size_t>(s) * H;
        const int32_t* prev = (s == 0) ? d_df_tokens_ : (d_df_drafts_ + (s - 1));
        hy4_embed_gather_f32(model_.embed_tokens(), prev, d_df_emb_, 1, H, V, cu);
        hy4_rms_norm_bf16w(h_s, df.lc_hidden_norm, d_df_hn_, 1, H, eps, cu);
        hy4_rms_norm_bf16w(d_df_emb_, df.lc_embed_norm, d_df_en_, 1, H, eps, cu);
        cudaMemcpyAsync(d_df_cat_, d_df_hn_, static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, cu);
        cudaMemcpyAsync(d_df_cat_ + H, d_df_en_, static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, cu);
        bf16_linear(d_df_cat_, df.lc_gate_proj, d_dense_gate_, 1);
        bf16_linear(d_df_cat_, df.lc_up_proj, d_dense_up_, 1);
        hy4_swiglu_unclamped(d_dense_gate_, d_dense_up_, d_df_act_, 1, I, cu);
        bf16_linear(d_df_act_, df.lc_down_proj, d_df_low_, 1);
        hy4_dfly_scale_f32(d_df_low_, df.lc_slot_scale, s, R, cu);
        bf16_linear(d_df_low_, df.lc_out_proj, d_df_delta_, 1);
        float* row_logits = d_df_logits_ + static_cast<size_t>(s) * V;
        hy4_add_f32(row_logits, d_df_delta_, row_logits, V, cu);
        hy4_dfly_argmax_f32(row_logits, V, d_df_drafts_ + s, cu);
        if (df.has_confidence_head) {
            hy4_dfly_confidence(h_s, df.confidence_with_lc ? d_df_low_ : nullptr, df.conf_weight, df.conf_bias,
                                d_df_conf_, s, H, df.confidence_with_lc ? R : 0, cu);
        }
    }
    cudaStreamSynchronize(cu);
    if (h2d_sync_ptr_) h2d_sync_ptr_->inputs_recorded = false;
    n_drafts_ = Q;
    return {};
}

model::Result Hy4Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    n = 0;
    if (!model_.dfly_enabled() || n_drafts_ <= 0) return {};
    const DflyWeights& df = model_.dfly();
    const int take = std::min({n_drafts_, max_n, df.num_drafts});
    if (take <= 0) return {};
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    if (cudaMemcpyAsync(ids, d_df_drafts_, static_cast<size_t>(take) * sizeof(int32_t), cudaMemcpyDeviceToHost, cu) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: draft_end ids D2H copy failed"};
    }
    if (df.has_confidence_head &&
        cudaMemcpyAsync(conf, d_df_conf_, static_cast<size_t>(take) * sizeof(float), cudaMemcpyDeviceToHost, cu) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: draft_end conf D2H copy failed"};
    }
    if (cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: draft_end stream synchronize failed"};
    }
    if (!df.has_confidence_head)
        for (int i = 0; i < take; ++i) conf[i] = 0.85f;
    n = take;
    (void)need;
    return {};
}


}  // namespace moengine::models::hy4flash
