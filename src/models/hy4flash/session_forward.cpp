// src/models/hy4flash/session_forward.cpp - Hy4Session prefill/decode forward loops, vision, sampling, and continuous batching.
#include "models/hy4flash/session_internal.hpp"
#include <climits>

namespace moengine::models::hy4flash {

model::Result Hy4Session::run_tokens(const int32_t* tokens, int T, int64_t pos, bool need_logits,
                                     int32_t rope_base, const int32_t* mrope3, const float* emb_rows) {
    if (can_decode_doorbell(T, pos, mrope3, emb_rows)) {
        return run_decode_doorbell(tokens, T, pos, need_logits, rope_base);
    }
    SegSpec seg{this, tokens, T, pos, rope_base, mrope3, emb_rows};
    return run_segments(&seg, 1, need_logits);
}

model::Result Hy4Session::run_segments(const SegSpec* segs, int n_segs, bool need_logits) {
    cuda_err_.clear();
    if (n_segs <= 0) return {};
    int T = 0;
    int64_t max_end = 0;
    for (int s = 0; s < n_segs; ++s) {
        if (segs[s].n_tokens <= 0) continue;
        if (model::Result r = segs[s].session->ensure_kv_capacity(segs[s].pos + segs[s].n_tokens); !r.ok()) return r;
        T += segs[s].n_tokens;
        max_end = std::max(max_end, segs[s].pos + segs[s].n_tokens);
    }
    if (T <= 0) return {};
    const int capT = chunk_cap();
    if (T > capT) {
        return {model::Status::Error, "hy4flash: internal subchunk overflow"};
    }

    const Hy4Meta& m = model_.meta();
    const int H = m.hidden_size;
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);

    // Ensure any async VRAM expert promotions from the previous step have completed before compute reads cache.
    model_.sync_dma_on_compute(cu);
    model_.expert_cache().begin_step();

    // Lazily ensure row-tiled indexer score scratch [kIdxScoreTile, alloc_grp] if any sequence exceeds index_topk (2048).
    if (model::Result r = ensure_idx_scores_scratch(max_end); !r.ok()) return r;

    // Wait for any prior async H2D from pinned input staging before overwriting on CPU.
    if (h2d_sync_ptr_ && h2d_sync_ptr_->inputs_recorded && h2d_sync_ptr_->inputs_ev) {
        cudaEventSynchronize(static_cast<cudaEvent_t>(h2d_sync_ptr_->inputs_ev));  // sync-ok: guard pinned input reuse
        h2d_sync_ptr_->inputs_recorded = false;
    }

    // Flatten tokens across segments into pinned host staging for batched embed / dense / MoE layers.
    {
        int off = 0;
        for (int s = 0; s < n_segs; ++s) {
            if (segs[s].n_tokens <= 0) continue;
            std::memcpy(h_flat_tokens_ + off, segs[s].tokens, static_cast<size_t>(segs[s].n_tokens) * sizeof(int32_t));
            off += segs[s].n_tokens;
        }
    }

    {
        int off = 0;
        for (int s = 0; s < n_segs; ++s) {
            const int st = segs[s].n_tokens;
            if (st <= 0) continue;
            const int32_t base = segs[s].rope_base >= 0 ? segs[s].rope_base : static_cast<int32_t>(segs[s].pos);
            for (int i = 0; i < st; ++i) {
                int32_t* dst3 = h_mrope_pos_ + (static_cast<size_t>(off) + i) * 3;
                if (segs[s].mrope3) {
                    const int32_t* src3 = segs[s].mrope3 + static_cast<size_t>(i) * 3;
                    dst3[0] = src3[0];
                    dst3[1] = src3[1];
                    dst3[2] = src3[2];
                } else {
                    dst3[0] = dst3[1] = dst3[2] = base + i;
                }
            }
            off += st;
        }
    }
    if (d_mrope_pos_)
        cudaMemcpyAsync(d_mrope_pos_, h_mrope_pos_, static_cast<size_t>(T) * 3 * sizeof(int32_t),
                        cudaMemcpyHostToDevice, cu);
    const int32_t* mrope_dev = d_mrope_pos_;

    if (model_.dfly_enabled()) {
        for (int s = 0; s < n_segs; ++s) {
            Hy4Session* ss = static_cast<Hy4Session*>(segs[s].session);
            if (ss && ss->win_capture_) ss->dfly_snapshot_window(segs[s], cu);
        }
    }
    {
        int off = 0;
        for (int s = 0; s < n_segs; ++s) {
            const int st = segs[s].n_tokens;
            if (st <= 0) continue;
            Hy4Session* ss = static_cast<Hy4Session*>(segs[s].session);
            if (ss && ss->win_capture_ && ss->d_win_pos3_ && st <= kMaxBatchRows)
                cudaMemcpyAsync(ss->d_win_pos3_, h_mrope_pos_ + static_cast<size_t>(off) * 3,
                                static_cast<size_t>(st) * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, cu);
            off += st;
        }
    }

    // Issue async SSD Engram prefetch for Engram layer 0 immediately (hidden behind embed + layer 0!).
    auto& engram = model_.engram_tables();
    const int n_eg_layers = engram.num_layers();
    const int n_eg_heads = engram.total_heads();
    const size_t eg_row_bytes = static_cast<size_t>(engram.head_dim()) * 2u;
    std::vector<ngram::PleReader::Ticket> eg_tickets(static_cast<size_t>(n_eg_layers));
    std::vector<bool> eg_issued(static_cast<size_t>(n_eg_layers), false);
    std::vector<size_t> eg_raw_bytes(static_cast<size_t>(n_eg_layers), 0);
    std::vector<size_t> eg_mask_bytes(static_cast<size_t>(n_eg_layers), 0);

    auto issue_engram = [&](int ei) -> model::Result {
        if (ei < 0 || ei >= n_eg_layers || eg_issued[static_cast<size_t>(ei)]) return {};
        if (!h_engram_raw_ || !h_engram_mask_) {
            return {model::Status::Error, "hy4flash: Engram pinned host staging not initialized"};
        }
        const size_t eiu = static_cast<size_t>(ei);
        if (h2d_sync_ptr_ && eiu < h2d_sync_ptr_->engram_ev.size() &&
            h2d_sync_ptr_->engram_recorded[eiu] && h2d_sync_ptr_->engram_ev[eiu]) {
            cudaEventSynchronize(static_cast<cudaEvent_t>(h2d_sync_ptr_->engram_ev[eiu]));  // sync-ok: guard pinned Engram buffer reuse
            h2d_sync_ptr_->engram_recorded[eiu] = false;
        }
        std::vector<uint32_t> all_rows;
        all_rows.reserve(static_cast<size_t>(T) * static_cast<size_t>(n_eg_heads));
        uint8_t* mask_dst = h_engram_mask_ + eiu * static_cast<size_t>(capT);
        size_t mask_off = 0;
        std::vector<uint32_t> seg_rows;
        std::vector<uint8_t> seg_mask;
        for (int s = 0; s < n_segs; ++s) {
            if (segs[s].n_tokens <= 0) continue;
            engram.compute_rows(ei, segs[s].tokens, segs[s].n_tokens, segs[s].pos,
                                segs[s].session->engram_state_.prev_tokens.data(), seg_rows, seg_mask);
            all_rows.insert(all_rows.end(), seg_rows.begin(), seg_rows.end());
            if (!seg_mask.empty()) {
                if (mask_off + seg_mask.size() > static_cast<size_t>(capT)) {
                    return {model::Status::Error, "hy4flash: Engram mask staging overflow"};
                }
                std::memcpy(mask_dst + mask_off, seg_mask.data(), seg_mask.size());
                mask_off += seg_mask.size();
            }
        }
        const size_t raw_sz = all_rows.size() * eg_row_bytes;
        if (raw_sz > h_engram_raw_stride_) {
            return {model::Status::Error, "hy4flash: Engram raw staging overflow"};
        }
        uint8_t* raw_dst = h_engram_raw_ + eiu * h_engram_raw_stride_;
        eg_raw_bytes[eiu] = raw_sz;
        eg_mask_bytes[eiu] = mask_off;
        eg_tickets[eiu] = engram.layer(ei).reader.issue(all_rows.data(), all_rows.size(), raw_dst);
        eg_issued[eiu] = true;
        return {};
    };
    for (int ei = 0; ei < n_eg_layers; ++ei) {
        if (model::Result er = issue_engram(ei); !er.ok()) return er;
    }

    // 1. Embed tokens -> replicate across 4 iHC streams [T, 4, hidden].
    cudaMemcpyAsync(d_tokens_, h_flat_tokens_, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, cu);
    if (h2d_sync_ptr_ && h2d_sync_ptr_->inputs_ev) {
        cudaEventRecord(static_cast<cudaEvent_t>(h2d_sync_ptr_->inputs_ev), cu);
        h2d_sync_ptr_->inputs_recorded = true;
    }
    hy4_embed_replicate(model_.embed_tokens(), d_tokens_, d_streams_, T, H, m.vocab_size, cu);
    {
        int ro = 0;
        for (int s = 0; s < n_segs; ++s) {
            const int st = segs[s].n_tokens;
            if (st <= 0) continue;
            if (segs[s].emb_rows && d_embed_rows_) {
                cudaMemcpyAsync(d_embed_rows_, segs[s].emb_rows, static_cast<size_t>(st) * H * sizeof(float),
                                cudaMemcpyHostToDevice, cu);
                hy4_embed_rows_replicate(d_embed_rows_, d_streams_ + static_cast<size_t>(ro) * kHcMult * H, st, H, cu);
            }
            ro += st;
        }
    }

    moengine::kernels::HcPlainArgs hc_args;
    hc_args.n_embd = H;
    hc_args.rms_eps = m.rms_norm_eps;
    hc_args.hc_eps = m.hc_eps;
    hc_args.magnitude = m.hc_magnitude;
    const int coef_stride = moengine::kernels::hc_plain_coef_stride(8);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(m.qk_head_dim()));

    // 2. Run all 42 decoder layers (ALL dense BF16 GEMMs & LatentMoE batched once across all segments!).
    for (int l = 0; l < m.num_hidden_layers; ++l) {
        const LayerWeights& lw = model_.layers()[static_cast<size_t>(l)];

        if (lw.engram_idx >= 0) {
            const int ei = lw.engram_idx;
            const size_t eiu = static_cast<size_t>(ei);
            if (!eg_issued[eiu]) {
                if (model::Result er = issue_engram(ei); !er.ok()) return er;
            }
            std::string eerr;
            if (!engram.layer(ei).reader.collect(eg_tickets[eiu], eerr)) {
                return {model::Status::Error, "hy4flash: Engram SSD read failed: " + eerr};
            }
            if (ei + 1 < n_eg_layers) {
                if (model::Result er = issue_engram(ei + 1); !er.ok()) return er;
            }

            const uint8_t* raw_src = h_engram_raw_ + eiu * h_engram_raw_stride_;
            const uint8_t* mask_src = h_engram_mask_ + eiu * static_cast<size_t>(capT);
            cudaMemcpyAsync(d_engram_raw_, raw_src, eg_raw_bytes[eiu], cudaMemcpyHostToDevice, cu);
            cudaMemcpyAsync(d_engram_mask_, mask_src, eg_mask_bytes[eiu], cudaMemcpyHostToDevice, cu);
            if (h2d_sync_ptr_ && eiu < h2d_sync_ptr_->engram_ev.size() && h2d_sync_ptr_->engram_ev[eiu]) {
                cudaEventRecord(static_cast<cudaEvent_t>(h2d_sync_ptr_->engram_ev[eiu]), cu);
                h2d_sync_ptr_->engram_recorded[eiu] = true;
            }

            hy4_engram_lookup_norm(d_engram_raw_, lw.engram.lookup_norms, d_engram_mask_, d_engram_emb_,
                                   T, n_eg_heads, m.engram_head_dim, cu);
            bf16_linear(d_engram_emb_, lw.engram.kv_proj_w, d_engram_kv_, T);
            hy4_add_bias_bf16(d_engram_kv_, lw.engram.kv_proj_b, T, (kHcMult + 1) * H, cu);
            hy4_engram_combine_add(d_engram_kv_, d_streams_, lw.engram.norm_key, lw.engram.norm_query,
                                   lw.engram.unified_pre_gamma, lw.engram.unified_per_hc_scales,
                                   d_engram_mask_, T, kHcMult, H, cu);
        }

        // ---- Attention sublayer ----
        moengine::kernels::hc_mixes_plain(d_streams_, lw.hc_attn.fn, lw.hc_attn.scale, lw.hc_attn.base,
                                          T, 8, hc_args, d_hc_ws_, d_hc_coef_, cu);
        moengine::kernels::hc_pre(d_streams_, d_hc_coef_, coef_stride, T, H, d_normed_, cu);
        hy4_rms_norm_bf16w(d_normed_, lw.input_norm, d_normed_, T, H, m.rms_norm_eps, cu);

        const int nh = m.heads_for(l);
        const float rope_theta = static_cast<float>(m.rope_theta_for(l));

        // Batched projections across all T tokens (reads weights ONCE for c=1..16!).
        bf16_linear(d_normed_, lw.attn.q_a_proj, d_q_a_, T);
        hy4_rms_norm_bf16w(d_q_a_, lw.attn.q_a_norm, d_q_a_, T, m.q_lora_rank, m.rms_norm_eps, cu);
        bf16_linear(d_q_a_, lw.attn.q_b_proj, d_q_b_, T);
        bf16_linear(d_normed_, lw.attn.kv_a_proj, d_kv_a_, T);
        bf16_linear(d_normed_, lw.attn.linear_gate, d_attn_gate_, T);
        if (lw.attn.has_indexer) {
            bf16_linear(d_normed_, lw.attn.indexer.token_key_proj, d_idx_k_proj_, T);
            if (max_end > m.index_topk) {
                bf16_linear(d_q_a_, lw.attn.indexer.query_proj, d_idx_q_, T);
                bf16_linear(d_normed_, lw.attn.indexer.head_weight_proj, d_idx_hw_, T);
            }
        }

        // Per-segment RoPE + KV cache write (packs q_nope [nh, T, 192] and q_rot [T, nh, 64] across ALL segments!).
        const int64_t kv_b_head_stride = static_cast<int64_t>(m.qk_nope_head_dim + m.v_head_dim) * m.kv_lora_rank;
        const uint16_t* wv_base = lw.attn.kv_b_proj.data + static_cast<int64_t>(m.qk_nope_head_dim) * m.kv_lora_rank;
        int row_off = 0;
        for (int s = 0; s < n_segs; ++s) {
            const int st = segs[s].n_tokens;
            if (st <= 0) continue;
            Hy4Session* ss = segs[s].session;
            const int spos = static_cast<int>(segs[s].pos);
            const int seg_ring = lw.is_swa ? ss->swa_ring_slots_ : 0;
            uint16_t* kv_cache = lw.is_swa
                                     ? (ss->swa_kv_rings_ + static_cast<size_t>(lw.swa_idx) * static_cast<size_t>(ss->swa_ring_slots_) * m.kv_latent_dim())
                                     : reinterpret_cast<uint16_t*>(ss->sparse_kv_[static_cast<size_t>(lw.sparse_idx)].data());

            hy4_mla_prep_and_kv_write(d_q_b_ + static_cast<size_t>(row_off) * nh * m.qk_head_dim(),
                                      d_kv_a_ + static_cast<size_t>(row_off) * m.kv_latent_dim(),
                                      lw.attn.kv_a_norm, d_q_nope_, d_q_rot_, kv_cache,
                                      mrope_dev ? mrope_dev + static_cast<size_t>(row_off) * 3 : nullptr,
                                      st, spos, seg_ring, nh,
                                      m.kv_lora_rank, m.qk_nope_head_dim, m.qk_rope_head_dim,
                                      m.rms_norm_eps, rope_theta,
                                      m.mrope_section[0], m.mrope_section[1], m.mrope_section[2], cu,
                                      T, row_off);
            row_off += st;
        }

        // Batched W_k absorption across ALL T tokens (reads kv_b_proj ONCE for c=1..16!).
        bf16_strided_batched(d_q_nope_, false, lw.attn.kv_b_proj.data, false, kv_b_head_stride,
                             d_q_abs_, m.kv_lora_rank, T, m.qk_nope_head_dim, nh);
        hy4_mla_pack_query(d_q_abs_, d_q_rot_, d_query_, T, nh, m.kv_lora_rank, m.qk_rope_head_dim, cu);

        // Per-segment Compressed Indexer & absorbed MLA attention (writes directly into [nh, T, 512]).
        row_off = 0;
        for (int s = 0; s < n_segs; ++s) {
            const int st = segs[s].n_tokens;
            if (st <= 0) continue;
            Hy4Session* ss = segs[s].session;
            const int spos = static_cast<int>(segs[s].pos);
            uint16_t* kv_cache = lw.is_swa
                                     ? (ss->swa_kv_rings_ + static_cast<size_t>(lw.swa_idx) * static_cast<size_t>(ss->swa_ring_slots_) * m.kv_latent_dim())
                                     : reinterpret_cast<uint16_t*>(ss->sparse_kv_[static_cast<size_t>(lw.sparse_idx)].data());

            const int32_t* topk_idx_ptr = nullptr;
            const int32_t* topk_cnt_ptr = nullptr;
            if (lw.attn.has_indexer) {
                const int si = lw.sparse_idx;
                uint16_t* pooled_k = reinterpret_cast<uint16_t*>(ss->sparse_idx_k_[static_cast<size_t>(si)].data());
                hy4_indexpool_update(d_idx_k_proj_ + static_cast<size_t>(row_off) * m.index_head_dim,
                                     lw.attn.indexer.token_key_norm,
                                     lw.attn.indexer.key_val_proj, lw.attn.indexer.key_gate_proj,
                                     lw.attn.indexer.intra_group_ape, lw.attn.indexer.key_norm,
                                     ss->sparse_raw_k_tail_[static_cast<size_t>(si)],
                                     ss->sparse_tail_pos3_[static_cast<size_t>(si)],
                                     pooled_k,
                                     mrope_dev ? mrope_dev + static_cast<size_t>(row_off) * 3 : nullptr, st, spos,
                                     m.rms_norm_eps, rope_theta,
                                     m.mrope_section[0], m.mrope_section[1], m.mrope_section[2], cu);
                if (ss->win_capture_ && ss->d_win_norm_k_) {
                    const uint16_t* cur_norm_k = ss->sparse_raw_k_tail_[static_cast<size_t>(si)] + 4 * 128;
                    cudaMemcpyAsync(ss->d_win_norm_k_ + static_cast<size_t>(si) * kMaxBatchRows * 128,
                                    cur_norm_k, static_cast<size_t>(st) * 128 * sizeof(uint16_t),
                                    cudaMemcpyDeviceToDevice, cu);
                }
                float* seg_idx_q = d_idx_q_ + static_cast<size_t>(row_off) * m.index_n_heads * m.index_head_dim;
                float* seg_idx_hw = d_idx_hw_ + static_cast<size_t>(row_off) * m.index_n_heads;
                if (spos + st > m.index_topk) {
                    hy4_indexpool_prep_query(seg_idx_q, seg_idx_hw,
                                             mrope_dev ? mrope_dev + static_cast<size_t>(row_off) * 3 : nullptr,
                                             st, spos,
                                             m.index_n_heads, m.index_head_dim, m.qk_rope_head_dim, rope_theta,
                                             m.mrope_section[0], m.mrope_section[1], m.mrope_section[2], cu);
                }
                for (int ioff = 0; ioff < st; ioff += kIdxScoreTile) {
                    const int it = std::min(kIdxScoreTile, st - ioff);
                    hy4_indexpool_select(seg_idx_q + static_cast<size_t>(ioff) * m.index_n_heads * m.index_head_dim,
                                         seg_idx_hw + static_cast<size_t>(ioff) * m.index_n_heads,
                                         pooled_k, d_idx_scores_,
                                         d_topk_idx_ + static_cast<size_t>(ioff) * m.index_topk,
                                         d_topk_cnt_ + ioff,
                                         it, spos + ioff, static_cast<int>(idx_scores_groups_),
                                         m.index_n_heads, m.index_head_dim, m.compressed_indexer_group_topk,
                                         m.index_topk, cu);
                }
                topk_idx_ptr = d_topk_idx_;
                topk_cnt_ptr = d_topk_cnt_;
                if (ss->win_capture_ && ss->d_cap_topk_) {
                    const int plane = ss->producer_plane_of_layer_[static_cast<size_t>(l)];
                    if (plane >= 0) {
                        cudaMemcpyAsync(ss->d_cap_topk_ + static_cast<size_t>(plane) * kMaxBatchRows * m.index_topk,
                                        d_topk_idx_, static_cast<size_t>(st) * m.index_topk * sizeof(int32_t),
                                        cudaMemcpyDeviceToDevice, cu);
                        cudaMemcpyAsync(ss->d_cap_topk_cnt_ + static_cast<size_t>(plane) * kMaxBatchRows,
                                        d_topk_cnt_, static_cast<size_t>(st) * sizeof(int32_t),
                                        cudaMemcpyDeviceToDevice, cu);
                    }
                }
            }

            hy4_mla_attend(d_query_ + static_cast<size_t>(row_off) * nh * m.kv_latent_dim(),
                           kv_cache, lw.attn.sinks, topk_idx_ptr, topk_cnt_ptr,
                           d_attn_latent_, d_mla_splitk_, st, spos,
                           lw.is_swa ? m.sliding_window : 0, ss->swa_ring_slots_, nh, m.kv_lora_rank, m.qk_rope_head_dim,
                           m.index_topk, attn_scale, cu, T, row_off);
            row_off += st;
        }

        // Batched W_v up-projection & sigmoid gate across ALL T tokens (reads kv_b_proj ONCE for c=1..16!).
        bf16_strided_batched(d_attn_latent_, false, wv_base, true, kv_b_head_stride,
                             d_attn_v_, m.v_head_dim, T, m.kv_lora_rank, nh);
        hy4_mla_gate_mul(d_attn_v_, d_attn_gate_, d_attn_gated_, T, nh, m.v_head_dim, cu);

        // Batched o_proj + post_proj_norm + iHC post
        bf16_linear(d_attn_gated_, lw.attn.o_proj, d_sub_out_, T);
        if (lw.attn.post_proj_norm) {
            hy4_rms_norm_bf16w(d_sub_out_, lw.attn.post_proj_norm, d_sub_out_, T, H, m.rms_norm_eps, cu);
        }
        moengine::kernels::hc_post(d_sub_out_, d_streams_, d_hc_coef_, coef_stride, T, H, d_streams_tmp_, cu);
        std::swap(d_streams_, d_streams_tmp_);

        // ---- Batched FFN / LatentMoE sublayer ----
        moengine::kernels::hc_mixes_plain(d_streams_, lw.hc_mlp.fn, lw.hc_mlp.scale, lw.hc_mlp.base,
                                          T, 8, hc_args, d_hc_ws_, d_hc_coef_, cu);
        moengine::kernels::hc_pre(d_streams_, d_hc_coef_, coef_stride, T, H, d_normed_, cu);
        hy4_rms_norm_bf16w(d_normed_, lw.post_attn_norm, d_normed_, T, H, m.rms_norm_eps, cu);

        if (!lw.is_moe) {
            bf16_linear(d_normed_, lw.dense.gate_proj, d_dense_gate_, T);
            bf16_linear(d_normed_, lw.dense.up_proj, d_dense_up_, T);
            hy4_swiglu_unclamped(d_dense_gate_, d_dense_up_, d_dense_h_, T, m.intermediate_size, cu);
            bf16_linear(d_dense_h_, lw.dense.down_proj, d_sub_out_, T);
            if (lw.dense.post_fc2_norm) {
                hy4_rms_norm_bf16w(d_sub_out_, lw.dense.post_fc2_norm, d_sub_out_, T, H, m.rms_norm_eps, cu);
            }
        } else {
            moengine::kernels::RouterArgs rargs;
            rargs.n_expert = m.n_routed_experts;
            rargs.n_embd = H;
            rargs.k = m.num_experts_per_tok;
            rargs.weight_scale = m.routed_scaling_factor;
            rargs.gate = moengine::kernels::RouterGate::Sigmoid;
            moengine::kernels::router_bf16(d_normed_, lw.moe.router_gate.data, lw.moe.router_bias, T, rargs,
                                           d_router_logits_, d_router_ids_, d_router_w_, cu);
            bf16_linear(d_normed_, lw.moe.latent_down, d_latent_in_, T);
            run_moe_experts(lw, T);
        }
        moengine::kernels::hc_post(d_sub_out_, d_streams_, d_hc_coef_, coef_stride, T, H, d_streams_tmp_, cu);
        std::swap(d_streams_, d_streams_tmp_);
    }

    // Advance per-session Engram token history after all layers succeeded.
    for (int s = 0; s < n_segs; ++s) {
        if (segs[s].n_tokens > 0) {
            segs[s].session->engram_state_.advance(segs[s].tokens, segs[s].n_tokens,
                                                   segs[s].pos + segs[s].n_tokens, m.engram_pad_id);
        }
    }

    // 3. Final hc_head collapse (4 mixes) -> model.norm -> FP32-accumulated lm_head (only when logits needed).
    if (need_logits) {
        const int n_out = (T <= kMaxBatchRows) ? T : 1;
        const int row0 = T - n_out;
        const int head_stride = moengine::kernels::hc_plain_coef_stride(4);
        moengine::kernels::hc_mixes_plain(d_streams_ + static_cast<size_t>(row0) * kHcMult * H,
                                          model_.hc_head().fn, model_.hc_head().scale, model_.hc_head().base,
                                          n_out, 4, hc_args, d_hc_ws_, d_hc_coef_, cu);
        moengine::kernels::hc_pre(d_streams_ + static_cast<size_t>(row0) * kHcMult * H,
                                  d_hc_coef_, head_stride, n_out, H, d_normed_, cu);
        hy4_rms_norm_bf16w(d_normed_, model_.final_norm(), d_normed_, n_out, H, m.rms_norm_eps, cu);
        bf16_linear(d_normed_, model_.lm_head(), d_logits_, n_out);
        if (T <= kMaxBatchRows) {
            int ro = 0;
            for (int s = 0; s < n_segs; ++s) {
                Hy4Session* ss = static_cast<Hy4Session*>(segs[s].session);
                const int st = segs[s].n_tokens;
                if (ss && ss->win_capture_ && ss->d_cap_hidden_) {
                    cudaMemcpyAsync(ss->d_cap_hidden_, d_normed_ + static_cast<size_t>(ro) * H,
                                    static_cast<size_t>(st) * H * sizeof(float), cudaMemcpyDeviceToDevice, cu);
                    ss->cap_valid_ = true;
                }
                ro += st;
            }
        }
    }

    model_.expert_cache().note_tokens(T);
    if (!cuda_err_.empty()) {
        std::string err = std::move(cuda_err_);
        cuda_err_.clear();
        return {model::Status::Error, std::move(err)};
    }
    return {};
}

model::Result Hy4Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0 || r.tokens == nullptr) return {};
    shrink_shared_scratch_to_base();
    if (r.n_tokens > kMaxBatchRows) {
        return {model::Status::Error, "hy4flash: decode_window n_tokens exceeds kMaxBatchRows"};
    }
    if (r.pos == 0) reset_state();
    logit_row_base_ = 0;

    const bool need_logits = (r.next_token != nullptr || r.row_tokens != nullptr || r.logits != nullptr);
    win_capture_ = model_.dfly_enabled();
    win_mrope_base_ = mrope_pos_;
    const int32_t rope_base = static_cast<int32_t>(mrope_pos_);
    model::Result res = run_tokens(r.tokens, r.n_tokens, r.pos, need_logits, rope_base);
    win_capture_ = false;
    if (!res.ok()) return res;
    mrope_pos_ = win_mrope_base_ + r.n_tokens;

    const Hy4Meta& m = model_.meta();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);

    if (r.logits != nullptr) {
        const float* last_row = d_logits_ + static_cast<size_t>(r.n_tokens - 1) * m.vocab_size;
        if (cudaMemcpyAsync(r.logits, last_row, static_cast<size_t>(m.vocab_size) * sizeof(float),
                            cudaMemcpyDeviceToHost, cu) != cudaSuccess) {
            return {model::Status::Error, "hy4flash: logits D2H copy failed"};
        }
    }

    if (r.next_token != nullptr || r.row_tokens != nullptr) {
        moengine::kernels::SamplerParams sp;
        if (r.sampling != nullptr) {
            sp = *r.sampling;
        } else {
            sp.greedy = true;
            sp.temperature = 0.0f;
        }
        if (has_logit_bias_ && sp.logit_bias == nullptr) sp.logit_bias = d_logit_bias_;
        if (!sp.greedy && sp.temperature > 0.0f &&
            moengine::kernels::sampler_list_len(sp.top_k, m.vocab_size) > moengine::kernels::kSamplerNarrowMax &&
            !wide_sampler_reserved_) {
            if (!moengine::kernels::sampler_wide_reserve(m.vocab_size, cu)) {
                return {model::Status::Error, "hy4flash: sampler_wide_reserve failed"};
            }
            wide_sampler_reserved_ = true;
        }

        const int32_t* hist_dev = nullptr;
        int hist_len = 0;
        if (r.history != nullptr && r.history_len > 0 && sp.penalty_last_n > 0) {
            if (static_cast<size_t>(r.n_tokens) > static_cast<size_t>(INT32_MAX) / static_cast<size_t>(r.history_len)) {
                return {model::Status::Error, "hy4flash: sampler history size overflow"};
            }
            const size_t need = static_cast<size_t>(r.n_tokens) * static_cast<size_t>(r.history_len);
            if (need > static_cast<size_t>(history_cap_)) {
                if (d_history_) cudaFree(d_history_);
                d_history_ = nullptr;
                history_cap_ = 0;
                if (cudaMalloc(&d_history_, need * sizeof(int32_t)) != cudaSuccess) {
                    return {model::Status::Error, "hy4flash: history alloc failed"};
                }
                history_cap_ = static_cast<int>(need);
            }
            if (cudaMemcpyAsync(d_history_, r.history, need * sizeof(int32_t),
                                cudaMemcpyHostToDevice, cu) != cudaSuccess) {
                return {model::Status::Error, "hy4flash: history H2D copy failed"};
            }
            hist_dev = d_history_;
            hist_len = r.history_len;
        }

        moengine::kernels::sample_tokens(d_logits_, r.n_tokens, m.vocab_size, hist_dev, hist_len,
                                         sp, d_sample_out_, cu);
        int32_t* picks_ptr = (h_sample_out_ && r.n_tokens <= kMaxBatchRows) ? h_sample_out_ : nullptr;
        std::vector<int32_t> picks_fallback;
        if (!picks_ptr) {
            picks_fallback.resize(static_cast<size_t>(r.n_tokens));
            picks_ptr = picks_fallback.data();
        }
        if (cudaMemcpyAsync(picks_ptr, d_sample_out_, static_cast<size_t>(r.n_tokens) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
            cudaStreamSynchronize(cu) != cudaSuccess) {
            return {model::Status::Error, "hy4flash: sample readback failed"};
        }
        if (r.row_tokens) std::memcpy(r.row_tokens, picks_ptr, static_cast<size_t>(r.n_tokens) * sizeof(int32_t));
        if (r.next_token) *r.next_token = picks_ptr[r.n_tokens - 1];
    } else if (r.logits != nullptr) {
        if (cudaStreamSynchronize(cu) != cudaSuccess) {
            return {model::Status::Error, "hy4flash: logits stream synchronize failed"};
        }
    }

    return {};
}

model::Result Hy4Session::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0 || r.tokens == nullptr) return {};
    if (r.pos == 0) reset_state();
    have_anchor_ = false;
    cap_valid_ = false;
    win_snap_valid_ = false;
    n_drafts_ = 0;
    win_capture_ = false;
    logit_row_base_ = 0;
    if (model::Result res = ensure_kv_capacity(r.pos + r.n_tokens); !res.ok()) return res;

    int chunk = std::min(chunk_cap(), r.n_tokens);
    if (r.n_tokens > kTightScratch) {
        std::vector<int> cands;
        const int maxw = std::min(kMaxChunk, r.n_tokens);
        cands.push_back(maxw);
        for (int p = kMaxChunk / 2; p >= kTightScratch; p /= 2) {
            if (p < maxw) cands.push_back(p);
        }
        cands.push_back(kTightScratch);
        std::sort(cands.begin(), cands.end(), std::greater<int>());
        cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
        chunk = 0;
        for (int c : cands) {
            if (ensure_shared_scratch(c) && ensure_session_chunk(c, r.pos)) {
                chunk = c;
                break;
            }
        }
        if (chunk <= 0) {
            return {model::Status::Refused, "hy4flash: out of VRAM for prefill scratch / SWA ring"};
        }
    } else {
        if (!ensure_session_chunk(kTightScratch, r.pos) || !ensure_shared_scratch(kTightScratch)) {
            return {model::Status::Refused, "hy4flash: out of VRAM for SWA ring / indexer tail scratch"};
        }
        chunk = r.n_tokens;
    }

    if (chunk > kSubChunk) {
        moengine::log::info("moengine hy4flash", "prompt read: %d tokens, chunk %d (shared scratch %d)",
                            r.n_tokens, chunk, chunk_cap());
    }
    int done = 0;
    while (done < r.n_tokens) {
        if (r.stop && r.stop()) break;
        const int step = std::min(chunk, r.n_tokens - done);
        const bool is_last = (done + step == r.n_tokens);
        const int32_t chunk_rope = static_cast<int32_t>(mrope_pos_);
        if (model::Result res = run_tokens(r.tokens + done, step, r.pos + done, is_last && !r.more, chunk_rope);
            !res.ok()) {
            return res;
        }
        mrope_pos_ += step;
        done += step;
        if (r.progress) r.progress(done);
    }
    if (!r.more) {
        if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)) != cudaSuccess) {
            return {model::Status::Error, "hy4flash: prefill stream sync failed"};
        }
        shrink_swa_ring_to_base(r.pos + done, /*preserve_live=*/true);
        shrink_shared_scratch_to_base();
    }
    return {};
}

model::Result Hy4Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                        model::ImageGrid& grid) {
    if (!model_.vision_enabled()) return {model::Status::NotImplemented, "hy4flash: started without --vision"};
    return model_.encode_image(data, bytes, rows, n_rows, grid);
}

model::Result Hy4Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) {
    if (!model_.vision_enabled()) return {model::Status::NotImplemented, "hy4flash: started without --vision"};
    if (n_rows <= 0 || rows == nullptr) return {};
    const Hy4Meta& m = model_.meta();
    if (pos < 0 || pos + n_rows > max_ctx_)
        return {model::Status::Error, "hy4flash: the image passes the context"};
    const int cols = grid.nx, rws = grid.ny;
    if (cols <= 0 || rws <= 0 || static_cast<int64_t>(cols) * rws != n_rows)
        return {model::Status::Error, "hy4flash: bad image grid"};
    if (pos == 0) reset_state();
    have_anchor_ = false;
    cap_valid_ = false;
    win_snap_valid_ = false;
    n_drafts_ = 0;
    win_capture_ = false;
    if (model::Result r = ensure_kv_capacity(pos + n_rows); !r.ok()) return r;
    const int64_t base = mrope_pos_;
    const int H = m.hidden_size;
    const int pad_id = m.vision.image_token_id;
    std::vector<int32_t> pads;
    std::vector<int32_t> mrope3;
    int emb_chunk = std::min(chunk_cap(), n_rows);
    if (n_rows > kTightScratch) {
        std::vector<int> cands{std::min(kMaxChunk, n_rows)};
        for (int p = kMaxChunk / 2; p >= kTightScratch; p /= 2)
            if (p < n_rows) cands.push_back(p);
        cands.push_back(kTightScratch);
        std::sort(cands.begin(), cands.end(), std::greater<int>());
        cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
        emb_chunk = 0;
        for (int c : cands) {
            if (ensure_shared_scratch(c) && ensure_session_chunk(c, pos)) {
                emb_chunk = c;
                break;
            }
        }
        if (emb_chunk <= 0) {
            return {model::Status::Refused, "hy4flash: out of VRAM for vision prefill scratch"};
        }
    } else if (!ensure_session_chunk(kTightScratch, pos) || !ensure_shared_scratch(kTightScratch)) {
        return {model::Status::Refused, "hy4flash: out of VRAM for vision prefill scratch"};
    }
    for (int done = 0; done < n_rows;) {
        const int step = std::min(emb_chunk, n_rows - done);
        pads.assign(static_cast<size_t>(step), pad_id);
        mrope3.resize(static_cast<size_t>(step) * 3);
        for (int j = 0; j < step; ++j) {
            const int64_t idx = static_cast<int64_t>(done) + j;
            const int ri = static_cast<int>(idx / cols);
            const int ci = static_cast<int>(idx % cols);
            mrope3[static_cast<size_t>(j) * 3 + 0] = static_cast<int32_t>(base);
            mrope3[static_cast<size_t>(j) * 3 + 1] = static_cast<int32_t>(base + ri);
            mrope3[static_cast<size_t>(j) * 3 + 2] = static_cast<int32_t>(base + ci);
        }
        SegSpec seg;
        seg.session = this;
        seg.tokens = pads.data();
        seg.n_tokens = step;
        seg.pos = pos + done;
        seg.mrope3 = mrope3.data();
        seg.emb_rows = rows + static_cast<size_t>(done) * static_cast<size_t>(H);
        if (model::Result r = run_segments(&seg, 1, /*need_logits=*/false); !r.ok()) return r;
        done += step;
    }
    mrope_pos_ = base + std::max(rws, cols);
    return {};
}

model::Result Hy4Session::copy_logits(int row, float* out) {
    if (!out || row < 0 || row >= kMaxBatchRows) return {model::Status::Error, "hy4flash: copy_logits row out of range"};
    const int V = model_.meta().vocab_size;
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    if (cudaMemcpyAsync(out, d_logits_ + static_cast<size_t>(logit_row_base_ + row) * V, static_cast<size_t>(V) * sizeof(float),
                        cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
        cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: copy_logits readback failed"};
    }
    return {};
}

model::Result Hy4Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (n <= 0) return {};
    if (row0 < 0 || row0 + n > kMaxBatchRows) return {model::Status::Error, "hy4flash: row_logprobs out of range"};
    const int V = model_.meta().vocab_size;
    const size_t need = moengine::kernels::row_logprobs_scratch_floats(n, V);
    if (need > logprob_scratch_floats_) {
        if (d_logprob_scratch_) cudaFree(d_logprob_scratch_);
        d_logprob_scratch_ = nullptr;
        logprob_scratch_floats_ = 0;
        if (cudaMalloc(&d_logprob_scratch_, need * sizeof(float)) != cudaSuccess) {
            return {model::Status::Error, "hy4flash: logprobs scratch alloc failed"};
        }
        logprob_scratch_floats_ = need;
    }
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    if (cudaMemcpyAsync(d_logprob_picks_, picks, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, cu) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: row_logprobs picks H2D copy failed"};
    }
    moengine::kernels::row_logprobs(d_logits_ + static_cast<size_t>(logit_row_base_ + row0) * V, n, V, d_logprob_picks_, top,
                                    d_logprob_out_, d_logprob_scratch_, cu);
    if (cudaMemcpyAsync(out, d_logprob_out_,
                        static_cast<size_t>(n) * moengine::kernels::kLogprobStride * sizeof(float),
                        cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
        cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: row_logprobs readback failed"};
    }
    return {};
}

model::Result Hy4Session::set_logit_bias(const float* bias) {
    const int V = model_.meta().vocab_size;
    if (!bias) {
        has_logit_bias_ = false;
        return {};
    }
    if (!d_logit_bias_ && cudaMalloc(&d_logit_bias_, static_cast<size_t>(V) * sizeof(float)) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: logit_bias alloc failed"};
    }
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    // Synchronize stream after H2D so caller-owned `bias` is fully consumed before returning (#318).
    if (cudaMemcpyAsync(d_logit_bias_, bias, static_cast<size_t>(V) * sizeof(float), cudaMemcpyHostToDevice, cu) != cudaSuccess ||
        cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: logit_bias H2D copy failed"};
    }
    has_logit_bias_ = true;
    return {};
}

model::Result Hy4Session::resample_row(int row, const float* bias, int32_t& token) {
    if (row < 0 || row >= kMaxBatchRows) return {model::Status::Error, "hy4flash: resample_row out of range"};
    if (bias) {
        if (model::Result r = set_logit_bias(bias); !r.ok()) return r;
    }
    const int V = model_.meta().vocab_size;
    moengine::kernels::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.logit_bias = (bias || has_logit_bias_) ? d_logit_bias_ : nullptr;
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    moengine::kernels::sample_tokens(d_logits_ + static_cast<size_t>(logit_row_base_ + row) * V, 1, V, nullptr, 0, sp, d_sample_out_, cu);
    if (cudaMemcpyAsync(&token, d_sample_out_, sizeof(int32_t), cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
        cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "hy4flash: resample_row readback failed"};
    }
    return {};
}

void Hy4Session::reset_state() {
    engram_state_.reset(model_.meta().engram_pad_id);
    model_.expert_cache().reset_usage();
    mrope_pos_ = 0;
    win_mrope_base_ = 0;
    have_anchor_ = false;
    cap_valid_ = false;
    win_snap_valid_ = false;
    n_drafts_ = 0;
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    if (swa_kv_rings_ && swa_kv_ring_bytes_ > 0) {
        cudaMemsetAsync(swa_kv_rings_, 0, swa_kv_ring_bytes_, cu);
    }
    for (size_t si = 0; si < sparse_raw_k_tail_.size(); ++si) {
        if (sparse_raw_k_tail_[si]) cudaMemsetAsync(sparse_raw_k_tail_[si], 0, 4 * 128 * sizeof(uint16_t), cu);
        if (sparse_tail_pos3_[si]) cudaMemsetAsync(sparse_tail_pos3_[si], 0, 4 * 3 * sizeof(int32_t), cu);
    }
}


bool Hy4Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    model::Result res = ensure_kv_capacity(r.pos + r.n_tokens);
    if (!res.ok()) {
        err = res.message;
        return false;
    }
    return true;
}

bool Hy4Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string&) {
    batch_drawn_.assign(static_cast<size_t>(v.w.rows), 0);
    return true;
}

bool Hy4Session::batch_forward(const model::BatchView& v, std::string& err) {
    shrink_shared_scratch_to_base();
    std::vector<SegSpec> segs;
    segs.reserve(static_cast<size_t>(v.n));
    for (int i = 0; i < v.n; ++i) {
        auto* s = static_cast<Hy4Session*>(v.ss[i]);
        const model::DecodeRequest& r = v.reqs[i];
        if (r.pos == 0) s->reset_state();
        s->win_capture_ = model_.dfly_enabled();
        s->win_mrope_base_ = s->mrope_pos_;
        segs.push_back({s, r.tokens, r.n_tokens, r.pos, static_cast<int32_t>(s->mrope_pos_), nullptr, nullptr});
    }
    model::Result res;
    if (v.n == 1 && segs[0].session == this &&
        can_decode_doorbell(segs[0].n_tokens, segs[0].pos, nullptr, nullptr)) {
        res = run_decode_doorbell(segs[0].tokens, segs[0].n_tokens, segs[0].pos, /*need_logits=*/true,
                                  segs[0].rope_base);
    } else {
        res = run_segments(segs.data(), static_cast<int>(segs.size()), /*need_logits=*/true);
    }
    for (int i = 0; i < v.n; ++i) {
        auto* s = static_cast<Hy4Session*>(v.ss[i]);
        s->win_capture_ = false;
        s->mrope_pos_ = s->win_mrope_base_ + v.reqs[i].n_tokens;
    }
    if (!res.ok()) {
        err = res.message;
        return false;
    }

    // Sample each segment's rows from the batched d_logits_ buffer.
    const Hy4Meta& m = model_.meta();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    int row_off = 0;
    for (int i = 0; i < v.n; ++i) {
        auto* s = static_cast<Hy4Session*>(v.ss[i]);
        const model::DecodeRequest& r = v.reqs[i];
        const float* seg_logits = d_logits_ + static_cast<size_t>(row_off) * m.vocab_size;
        if (r.logits != nullptr) {
            if (cudaMemcpyAsync(r.logits, seg_logits + static_cast<size_t>(r.n_tokens - 1) * m.vocab_size,
                                static_cast<size_t>(m.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, cu) !=
                cudaSuccess) {
                err = "hy4flash: batch logits D2H failed";
                return false;
            }
        }
        moengine::kernels::SamplerParams sp;
        if (r.sampling != nullptr) sp = *r.sampling;
        else { sp.greedy = true; sp.temperature = 0.0f; }
        if (s->has_logit_bias_ && sp.logit_bias == nullptr) sp.logit_bias = s->d_logit_bias_;
        if (!sp.greedy && sp.temperature > 0.0f &&
            moengine::kernels::sampler_list_len(sp.top_k, m.vocab_size) > moengine::kernels::kSamplerNarrowMax &&
            !wide_sampler_reserved_) {
            if (!moengine::kernels::sampler_wide_reserve(m.vocab_size, cu)) {
                err = "hy4flash: sampler_wide_reserve failed";
                return false;
            }
            wide_sampler_reserved_ = true;
        }
        const int32_t* hist_dev = nullptr;
        int hist_len = 0;
        if (r.history != nullptr && r.history_len > 0 && sp.penalty_last_n > 0) {
            const int64_t need64 = static_cast<int64_t>(r.n_tokens) * static_cast<int64_t>(r.history_len);
            if (need64 <= 0 || need64 > INT32_MAX) {
                err = "hy4flash: history buffer size overflow";
                return false;
            }
            const int need = static_cast<int>(need64);
            if (need > history_cap_) {
                if (d_history_) {
                    cudaFree(d_history_);
                    d_history_ = nullptr;
                    history_cap_ = 0;
                }
                if (cudaMalloc(&d_history_, static_cast<size_t>(need) * sizeof(int32_t)) != cudaSuccess) {
                    err = "hy4flash: history alloc failed";
                    return false;
                }
                history_cap_ = need;
            }
            if (cudaMemcpyAsync(d_history_, r.history, static_cast<size_t>(need) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, cu) != cudaSuccess) {
                err = "hy4flash: batch history H2D failed";
                return false;
            }
            hist_dev = d_history_;
            hist_len = r.history_len;
        }
        moengine::kernels::sample_tokens(seg_logits, r.n_tokens, m.vocab_size, hist_dev, hist_len,
                                         sp, d_sample_out_ + row_off, cu);
        row_off += r.n_tokens;
    }
    if (cudaMemcpyAsync(batch_drawn_.data(), d_sample_out_, static_cast<size_t>(v.w.rows) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
        cudaStreamSynchronize(cu) != cudaSuccess) {
        err = "hy4flash: batch sample_out D2H/sync failed";
        return false;
    }
    return true;
}

void Hy4Session::batch_take(const model::BatchView& v, int i) {
    logit_row_base_ = v.w.segs[static_cast<size_t>(i)].row0;
}

const int32_t* Hy4Session::batch_draw(const model::BatchView& v, int i, std::string&) {
    const auto* leader = static_cast<const Hy4Session*>(v.ss[0]);
    return leader->batch_drawn_.data() + v.w.segs[static_cast<size_t>(i)].row0;
}


}  // namespace moengine::models::hy4flash
