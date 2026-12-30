// src/models/hy4flash/session_graph.cpp - Hy4Session 42-layer CUDA Graph + mapped doorbell capture and execution.
#include "models/hy4flash/session_internal.hpp"

namespace moengine::models::hy4flash {

bool Hy4Session::can_decode_doorbell(int T, int64_t pos, const int32_t* mrope3, const float* emb_rows) const {
    const auto& diag = moengine::core::diagnostics();
    if (diag.hy4_decode_graph == moengine::core::Diag::TriState::Off) return false;
    const Hy4Meta& m = model_.meta();
    // On partial-cache offload (e.g. 24 GiB cards where CPU DDR5 misses take ~18 ms/tok), GPU doorbell spin-waiting
    // and victim-layer restrictions slightly trail the spin-free eager path. Auto-enable the 42-layer CUDA graph when
    // all routed experts fit in VRAM (0 CPU misses, 0 spin-wait) or when explicitly opted in via --diag-hy4-decode-graph on.
    const bool all_resident = (m.n_moe_layers == 0) ||
                              (model_.expert_cache().active_slots() >= m.n_moe_layers * m.n_routed_experts);
    if (!all_resident && diag.hy4_decode_graph != moengine::core::Diag::TriState::On) return false;
    const int max_t = std::clamp(diag.hy4_graph_max_t, 0, kDoorbellMaxT);
    if (T <= 0 || T > max_t || T > kDoorbellMaxT || pos < 0) return false;
    if (mrope3 != nullptr || emb_rows != nullptr) return false;
    if (!h_doorbell_ || !d_doorbell_ || !h_pos_ || !d_pos_ || !h_rope_pos_ || !d_rope_pos_ || !h_win_id_ || !d_win_id_) {
        return false;
    }
    if (m.n_moe_layers > kernels::kHy4DoorbellMaxLayers) return false;
    if (m.n_moe_layers > 0) {
        if (!cpu_pool_ptr_ || !moe_scratch_ptr_ || !model_.host_expert_arena() ||
            !model_.expert_cache().d_expert_table()) {
            return false;
        }
        if (m.routed_expert_hidden_size > kernels::kHy4DoorbellLatent) return false;
        if (T * m.num_experts_per_tok > kernels::kHy4DoorbellMaxPairs) return false;
        if (m.num_experts_per_tok > 32) return false;
    }
    if (model_.engram_tables().num_layers() > 0 && (!d_engram_raw_db_ || !d_engram_mask_db_)) return false;
    // Do not straddle the single->split-K (pos=31) or dense->sparse IndexPool (pos=index_topk) regime boundaries.
    if (pos < 31 && pos + T > 31) return false;
    if (pos < m.index_topk && pos + T > m.index_topk) return false;
    return true;
}

void Hy4Session::record_decode_doorbell_body(int T, int ctx_bucket, bool save_cap, bool need_logits,
                                             bool use_l2_readahead) {
    const Hy4Meta& m = model_.meta();
    const int H = m.hidden_size;
    const int K = m.num_experts_per_tok;
    const int latent = m.routed_expert_hidden_size;
    const int ff = m.moe_intermediate_size;
    const int max_slots = T * K;
    const bool use_splitk = (ctx_bucket >= 1);
    const bool dense_only = (ctx_bucket <= 1);
    const int bucket_groups = dense_only ? 0 : decode_ctx_bucket_groups(ctx_bucket, max_ctx_);
    const int n_eg_heads = model_.engram_tables().total_heads();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);

    float* s_cur = d_streams_;
    float* s_tmp = d_streams_tmp_;

    hy4_embed_replicate(model_.embed_tokens(), d_tokens_, s_cur, T, H, m.vocab_size, cu);

    moengine::kernels::HcPlainArgs hc_args;
    hc_args.n_embd = H;
    hc_args.rms_eps = m.rms_norm_eps;
    hc_args.hc_eps = m.hc_eps;
    hc_args.magnitude = m.hc_magnitude;
    const int coef_stride = moengine::kernels::hc_plain_coef_stride(8);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(m.qk_head_dim()));

    const size_t gu_bytes = static_cast<size_t>(ff) * (static_cast<size_t>(latent) / 64u * 36u);
    const size_t down_off = 2u * gu_bytes;
    const size_t tail_off = down_off + static_cast<size_t>(latent) * (static_cast<size_t>(ff) / 64u * 36u);

    for (int l = 0; l < m.num_hidden_layers; ++l) {
        const LayerWeights& lw = model_.layers()[static_cast<size_t>(l)];

        if (lw.engram_idx >= 0) {
            const size_t eiu = static_cast<size_t>(lw.engram_idx);
            const uint16_t* raw_dev = d_engram_raw_db_ + eiu * engram_db_raw_elems_;
            const uint8_t* mask_dev = d_engram_mask_db_ + eiu * static_cast<size_t>(kDoorbellMaxT);
            hy4_engram_lookup_norm(raw_dev, lw.engram.lookup_norms, mask_dev, d_engram_emb_,
                                   T, n_eg_heads, m.engram_head_dim, cu);
            bf16_linear(d_engram_emb_, lw.engram.kv_proj_w, d_engram_kv_, T);
            hy4_add_bias_bf16(d_engram_kv_, lw.engram.kv_proj_b, T, (kHcMult + 1) * H, cu);
            hy4_engram_combine_add(d_engram_kv_, s_cur, lw.engram.norm_key, lw.engram.norm_query,
                                   lw.engram.unified_pre_gamma, lw.engram.unified_per_hc_scales,
                                   mask_dev, T, kHcMult, H, cu);
        }

        // ---- Attention sublayer ----
        moengine::kernels::hc_mixes_plain(s_cur, lw.hc_attn.fn, lw.hc_attn.scale, lw.hc_attn.base,
                                          T, 8, hc_args, d_hc_ws_, d_hc_coef_, cu);
        moengine::kernels::hc_pre(s_cur, d_hc_coef_, coef_stride, T, H, d_normed_, cu);
        hy4_rms_norm_bf16w(d_normed_, lw.input_norm, d_normed_, T, H, m.rms_norm_eps, cu);

        const int nh = m.heads_for(l);
        const float rope_theta = static_cast<float>(m.rope_theta_for(l));

        bf16_linear(d_normed_, lw.attn.q_a_proj, d_q_a_, T);
        hy4_rms_norm_bf16w(d_q_a_, lw.attn.q_a_norm, d_q_a_, T, m.q_lora_rank, m.rms_norm_eps, cu);
        bf16_linear(d_q_a_, lw.attn.q_b_proj, d_q_b_, T);
        bf16_linear(d_normed_, lw.attn.kv_a_proj, d_kv_a_, T);
        bf16_linear(d_normed_, lw.attn.linear_gate, d_attn_gate_, T);
        if (lw.attn.has_indexer) {
            bf16_linear(d_normed_, lw.attn.indexer.token_key_proj, d_idx_k_proj_, T);
            if (!dense_only) {
                bf16_linear(d_q_a_, lw.attn.indexer.query_proj, d_idx_q_, T);
                bf16_linear(d_normed_, lw.attn.indexer.head_weight_proj, d_idx_hw_, T);
            }
        }

        const int64_t kv_b_head_stride = static_cast<int64_t>(m.qk_nope_head_dim + m.v_head_dim) * m.kv_lora_rank;
        const uint16_t* wv_base = lw.attn.kv_b_proj.data + static_cast<int64_t>(m.qk_nope_head_dim) * m.kv_lora_rank;
        const int seg_ring = lw.is_swa ? swa_ring_slots_ : 0;
        uint16_t* kv_cache =
            lw.is_swa
                ? (swa_kv_rings_ + static_cast<size_t>(lw.swa_idx) * static_cast<size_t>(swa_ring_slots_) * m.kv_latent_dim())
                : reinterpret_cast<uint16_t*>(sparse_kv_[static_cast<size_t>(lw.sparse_idx)].data());

        hy4_mla_prep_and_kv_write_dpos(d_q_b_, d_kv_a_, lw.attn.kv_a_norm, d_q_nope_, d_q_rot_, kv_cache,
                                       T, d_pos_, d_rope_pos_, seg_ring, nh,
                                       m.kv_lora_rank, m.qk_nope_head_dim, m.qk_rope_head_dim,
                                       m.rms_norm_eps, rope_theta,
                                       m.mrope_section[0], m.mrope_section[1], m.mrope_section[2], cu);

        bf16_strided_batched(d_q_nope_, false, lw.attn.kv_b_proj.data, false, kv_b_head_stride,
                             d_q_abs_, m.kv_lora_rank, T, m.qk_nope_head_dim, nh);
        hy4_mla_pack_query(d_q_abs_, d_q_rot_, d_query_, T, nh, m.kv_lora_rank, m.qk_rope_head_dim, cu);

        const int32_t* topk_idx_ptr = nullptr;
        const int32_t* topk_cnt_ptr = nullptr;
        if (lw.attn.has_indexer) {
            const int si = lw.sparse_idx;
            uint16_t* pooled_k = reinterpret_cast<uint16_t*>(sparse_idx_k_[static_cast<size_t>(si)].data());
            hy4_indexpool_update_dpos(d_idx_k_proj_, lw.attn.indexer.token_key_norm,
                                      lw.attn.indexer.key_val_proj, lw.attn.indexer.key_gate_proj,
                                      lw.attn.indexer.intra_group_ape, lw.attn.indexer.key_norm,
                                      sparse_raw_k_tail_[static_cast<size_t>(si)],
                                      sparse_tail_pos3_[static_cast<size_t>(si)],
                                      pooled_k, T, d_pos_, d_rope_pos_,
                                      m.rms_norm_eps, rope_theta,
                                      m.mrope_section[0], m.mrope_section[1], m.mrope_section[2], cu);
            if (save_cap && d_win_norm_k_) {
                const uint16_t* cur_norm_k = sparse_raw_k_tail_[static_cast<size_t>(si)] + 4 * 128;
                cudaMemcpyAsync(d_win_norm_k_ + static_cast<size_t>(si) * kMaxBatchRows * 128,
                                cur_norm_k, static_cast<size_t>(T) * 128 * sizeof(uint16_t),
                                cudaMemcpyDeviceToDevice, cu);
            }
            if (!dense_only) {
                hy4_indexpool_prep_query_dpos(d_idx_q_, d_idx_hw_, T, d_rope_pos_,
                                              m.index_n_heads, m.index_head_dim, m.qk_rope_head_dim, rope_theta,
                                              m.mrope_section[0], m.mrope_section[1], m.mrope_section[2], cu);
            }
            hy4_indexpool_select_dpos(d_idx_q_, d_idx_hw_, pooled_k, d_idx_scores_, d_topk_idx_, d_topk_cnt_,
                                      T, d_pos_, static_cast<int>(idx_scores_groups_), bucket_groups, dense_only,
                                      m.index_n_heads, m.index_head_dim, m.compressed_indexer_group_topk,
                                      m.index_topk, cu);
            topk_idx_ptr = d_topk_idx_;
            topk_cnt_ptr = d_topk_cnt_;
            if (save_cap && d_cap_topk_) {
                const int plane = producer_plane_of_layer_[static_cast<size_t>(l)];
                if (plane >= 0) {
                    cudaMemcpyAsync(d_cap_topk_ + static_cast<size_t>(plane) * kMaxBatchRows * m.index_topk,
                                    d_topk_idx_, static_cast<size_t>(T) * m.index_topk * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, cu);
                    cudaMemcpyAsync(d_cap_topk_cnt_ + static_cast<size_t>(plane) * kMaxBatchRows,
                                    d_topk_cnt_, static_cast<size_t>(T) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, cu);
                }
            }
        }

        hy4_mla_attend_dpos(d_query_, kv_cache, lw.attn.sinks, topk_idx_ptr, topk_cnt_ptr,
                            d_attn_latent_, d_mla_splitk_, T, d_pos_, use_splitk,
                            lw.is_swa ? m.sliding_window : 0, swa_ring_slots_, nh, m.kv_lora_rank, m.qk_rope_head_dim,
                            m.index_topk, attn_scale, cu);

        bf16_strided_batched(d_attn_latent_, false, wv_base, true, kv_b_head_stride,
                             d_attn_v_, m.v_head_dim, T, m.kv_lora_rank, nh);
        hy4_mla_gate_mul(d_attn_v_, d_attn_gate_, d_attn_gated_, T, nh, m.v_head_dim, cu);

        bf16_linear(d_attn_gated_, lw.attn.o_proj, d_sub_out_, T);
        if (lw.attn.post_proj_norm) {
            hy4_rms_norm_bf16w(d_sub_out_, lw.attn.post_proj_norm, d_sub_out_, T, H, m.rms_norm_eps, cu);
        }
        moengine::kernels::hc_post(d_sub_out_, s_cur, d_hc_coef_, coef_stride, T, H, s_tmp, cu);
        std::swap(s_cur, s_tmp);

        // ---- FFN / LatentMoE sublayer ----
        moengine::kernels::hc_mixes_plain(s_cur, lw.hc_mlp.fn, lw.hc_mlp.scale, lw.hc_mlp.base,
                                          T, 8, hc_args, d_hc_ws_, d_hc_coef_, cu);
        moengine::kernels::hc_pre(s_cur, d_hc_coef_, coef_stride, T, H, d_normed_, cu);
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
            rargs.k = K;
            rargs.weight_scale = m.routed_scaling_factor;
            rargs.gate = moengine::kernels::RouterGate::Sigmoid;
            moengine::kernels::router_bf16(d_normed_, lw.moe.router_gate.data, lw.moe.router_bias, T, rargs,
                                           d_router_logits_, d_router_ids_, d_router_w_, cu);
            bf16_linear(d_normed_, lw.moe.latent_down, d_latent_in_, T);

            // 1. Partition VRAM hits vs RAM misses on-device and ring the host doorbell IMMEDIATELY so CPU AVX-VNNI
            //    workers overlap with GPU shared_experts, GPU FP4 hit experts, and GPU hit-combine!
            hy4_doorbell_plan_and_ring(d_router_ids_, d_router_w_, d_latent_in_, model_.expert_cache().d_expert_table(),
                                       lw.moe_idx, m.n_routed_experts, T, K, latent, d_win_id_,
                                       d_fp4_blobs_, d_fp4_bounds_, d_fp4_ids_, d_fp4_dst_ids_, d_doorbell_, cu);

            // 2. Shared experts FFN on GPU (overlapped with CPU routed misses).
            bf16_linear(d_normed_, lw.moe.shared_gate, d_dense_gate_, T);
            bf16_linear(d_normed_, lw.moe.shared_up, d_dense_up_, T);
            hy4_swiglu_unclamped(d_dense_gate_, d_dense_up_, d_dense_h_, T, ff * m.n_shared_experts, cu);
            bf16_linear(d_dense_h_, lw.moe.shared_down, d_shared_out_, T);

            // 3. VRAM-cached routed experts on Blackwell FP4 Tensor Cores (overlapped with CPU routed misses).
            moengine::prefill::fp4::quantize_tokens(d_latent_in_, T, latent, latent, d_fp4_a4x_, d_fp4_gsx_, cu,
                                                    /*two=*/true);
            moengine::prefill::fp4::plan_blocks(d_fp4_bounds_, max_slots, d_fp4_tile_off_, d_fp4_blk_off_, cu);
            moengine::prefill::fp4::Product p_gu;
            p_gu.n = max_slots;
            p_gu.blobs = d_fp4_blobs_;
            p_gu.w_off = 0;
            p_gu.w_rows = 2 * ff;
            p_gu.w_cols = latent;
            p_gu.a4 = d_fp4_a4x_;
            p_gu.gs = d_fp4_gsx_;
            p_gu.bounds = d_fp4_bounds_;
            p_gu.blk_off = d_fp4_blk_off_;
            p_gu.blocks = max_slots;
            p_gu.ids = d_fp4_ids_;
            p_gu.tokens = T;
            p_gu.dst = d_fp4_h_;
            p_gu.ld_dst = ff;
            p_gu.swiglu = true;
            p_gu.tail_off = tail_off;
            p_gu.clamp_limit = m.swiglu_limit;
            p_gu.two = true;
            moengine::prefill::fp4::run(p_gu, cu);
            moengine::prefill::fp4::quantize(d_fp4_h_, nullptr, d_fp4_bounds_, d_fp4_tile_off_, max_slots,
                                             d_fp4_a4h_, d_fp4_gsh_, ff, ff, max_slots, cu, /*two=*/true);
            moengine::prefill::fp4::Product p_dn;
            p_dn.n = max_slots;
            p_dn.blobs = d_fp4_blobs_;
            p_dn.w_off = down_off;
            p_dn.w_rows = latent;
            p_dn.w_cols = ff;
            p_dn.a4 = d_fp4_a4h_;
            p_dn.gs = d_fp4_gsh_;
            p_dn.bounds = d_fp4_bounds_;
            p_dn.tile_off = d_fp4_tile_off_;
            p_dn.blk_off = d_fp4_blk_off_;
            p_dn.blocks = max_slots;
            p_dn.dst = d_experts_out_;
            p_dn.dst_ids = d_fp4_dst_ids_;
            p_dn.ld_dst = latent;
            p_dn.two = true;
            moengine::prefill::fp4::run(p_dn, cu);

            // 4. Combine GPU-hit slots in VRAM while CPU is still finishing RAM misses.
            hy4_doorbell_combine_hits_f32(d_doorbell_, lw.moe_idx, d_experts_out_, d_router_w_, d_latent_out_,
                                          T, K, latent, cu);

            // 5. Optional L2 read-ahead of latent_up weights while awaiting CPU misses.
            if (use_l2_readahead && lw.moe.latent_up.data) {
                hy4_l2_readahead(lw.moe.latent_up.data,
                                 static_cast<size_t>(lw.moe.latent_up.rows) * static_cast<size_t>(lw.moe.latent_up.cols) * 2u,
                                 cu);
            }

            // 6. Wait for CPU misses and add the single pre-summed [T, latent] vector via float4 ld.global.cv.
            hy4_doorbell_wait_add_f32(d_doorbell_, lw.moe_idx, d_latent_out_, T, latent, d_win_id_, cu);
            bf16_linear(d_latent_out_, lw.moe.latent_up, d_sub_out_, T);
            hy4_add_f32(d_sub_out_, d_shared_out_, d_sub_out_, static_cast<int64_t>(T) * H, cu);
            if (lw.moe.combine_out_norm) {
                hy4_rms_norm_bf16w(d_sub_out_, lw.moe.combine_out_norm, d_sub_out_, T, H, m.rms_norm_eps, cu);
            }
        }
        moengine::kernels::hc_post(d_sub_out_, s_cur, d_hc_coef_, coef_stride, T, H, s_tmp, cu);
        std::swap(s_cur, s_tmp);
    }

    if (need_logits) {
        const int head_stride = moengine::kernels::hc_plain_coef_stride(4);
        moengine::kernels::hc_mixes_plain(s_cur, model_.hc_head().fn, model_.hc_head().scale, model_.hc_head().base,
                                          T, 4, hc_args, d_hc_ws_, d_hc_coef_, cu);
        moengine::kernels::hc_pre(s_cur, d_hc_coef_, head_stride, T, H, d_normed_, cu);
        hy4_rms_norm_bf16w(d_normed_, model_.final_norm(), d_normed_, T, H, m.rms_norm_eps, cu);
        bf16_linear(d_normed_, model_.lm_head(), d_logits_, T);
        if (save_cap && d_cap_hidden_) {
            cudaMemcpyAsync(d_cap_hidden_, d_normed_, static_cast<size_t>(T) * H * sizeof(float),
                            cudaMemcpyDeviceToDevice, cu);
        }
    }
}

model::Result Hy4Session::run_decode_doorbell(const int32_t* tokens, int T, int64_t pos, bool need_logits,
                                              int32_t rope_base) {
    if (model::Result r = ensure_kv_capacity(pos + T); !r.ok()) return r;

    const Hy4Meta& m = model_.meta();
    const int capT = chunk_cap();
    if (T > capT) {
        return {model::Status::Error, "hy4flash: internal subchunk overflow"};
    }
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);

    // Lazily ensure row-tiled indexer score scratch [kIdxScoreTile, alloc_grp] if sequence exceeds index_topk (2048).
    if (model::Result r = ensure_idx_scores_scratch(pos + T); !r.ok()) return r;

    const int ctx_bucket = decode_ctx_bucket(pos, T, m.index_topk);
    const bool save_cap = model_.dfly_enabled() && win_capture_;
    const int cap_idx = save_cap ? 1 : 0;
    const int log_idx = need_logits ? 1 : 0;

    if (graph_capture_failed_[T][ctx_bucket][cap_idx][log_idx]) {
        SegSpec seg{this, tokens, T, pos, rope_base, nullptr, nullptr};
        return run_segments(&seg, 1, need_logits);
    }

    // Ensure any async VRAM expert promotions from the previous step completed before updating device table.
    model_.sync_dma_on_compute(cu);
    auto& vcache = model_.expert_cache();
    vcache.begin_step();
    vcache.sync_device_table(cu);

    // Pre-fetch all Engram layers in parallel before launching the graph (for T <= 8, 4 tiny SSD/page-cache reads).
    auto& engram = model_.engram_tables();
    const int n_eg_layers = engram.num_layers();
    const size_t eg_row_bytes = static_cast<size_t>(engram.head_dim()) * 2u;
    if (n_eg_layers > 0) {
        if (!h_engram_raw_ || !h_engram_mask_) {
            return {model::Status::Error, "hy4flash: Engram pinned host staging not initialized"};
        }
        std::vector<ngram::PleReader::Ticket> eg_tickets(static_cast<size_t>(n_eg_layers));
        std::vector<size_t> eg_raw_bytes(static_cast<size_t>(n_eg_layers), 0);
        std::vector<size_t> eg_mask_bytes(static_cast<size_t>(n_eg_layers), 0);
        std::vector<uint32_t> seg_rows;
        std::vector<uint8_t> seg_mask;
        for (int ei = 0; ei < n_eg_layers; ++ei) {
            const size_t eiu = static_cast<size_t>(ei);
            if (h2d_sync_ptr_ && eiu < h2d_sync_ptr_->engram_ev.size() &&
                h2d_sync_ptr_->engram_recorded[eiu] && h2d_sync_ptr_->engram_ev[eiu]) {
                cudaEventSynchronize(static_cast<cudaEvent_t>(h2d_sync_ptr_->engram_ev[eiu]));  // sync-ok: guard pinned Engram reuse
                h2d_sync_ptr_->engram_recorded[eiu] = false;
            }
            engram.compute_rows(ei, tokens, T, pos, engram_state_.prev_tokens.data(), seg_rows, seg_mask);
            uint8_t* mask_dst = h_engram_mask_ + eiu * static_cast<size_t>(capT);
            if (!seg_mask.empty()) {
                std::memcpy(mask_dst, seg_mask.data(), seg_mask.size());
            }
            const size_t raw_sz = seg_rows.size() * eg_row_bytes;
            if (raw_sz > h_engram_raw_stride_ || raw_sz > engram_db_raw_elems_ * 2u ||
                seg_mask.size() > static_cast<size_t>(kDoorbellMaxT)) {
                return {model::Status::Error, "hy4flash: Engram doorbell staging overflow"};
            }
            uint8_t* raw_dst = h_engram_raw_ + eiu * h_engram_raw_stride_;
            eg_raw_bytes[eiu] = raw_sz;
            eg_mask_bytes[eiu] = seg_mask.size();
            eg_tickets[eiu] = engram.layer(ei).reader.issue(seg_rows.data(), seg_rows.size(), raw_dst);
        }
        for (int ei = 0; ei < n_eg_layers; ++ei) {
            const size_t eiu = static_cast<size_t>(ei);
            std::string eerr;
            if (!engram.layer(ei).reader.collect(eg_tickets[eiu], eerr)) {
                return {model::Status::Error, "hy4flash: Engram SSD read failed: " + eerr};
            }
            const uint8_t* raw_src = h_engram_raw_ + eiu * h_engram_raw_stride_;
            const uint8_t* mask_src = h_engram_mask_ + eiu * static_cast<size_t>(capT);
            cudaMemcpyAsync(d_engram_raw_db_ + eiu * engram_db_raw_elems_, raw_src, eg_raw_bytes[eiu],
                            cudaMemcpyHostToDevice, cu);
            cudaMemcpyAsync(d_engram_mask_db_ + eiu * static_cast<size_t>(kDoorbellMaxT), mask_src, eg_mask_bytes[eiu],
                            cudaMemcpyHostToDevice, cu);
            if (h2d_sync_ptr_ && eiu < h2d_sync_ptr_->engram_ev.size() && h2d_sync_ptr_->engram_ev[eiu]) {
                cudaEventRecord(static_cast<cudaEvent_t>(h2d_sync_ptr_->engram_ev[eiu]), cu);
                h2d_sync_ptr_->engram_recorded[eiu] = true;
            }
        }
    }

    // Guard pinned host input staging reuse, then upload tokens, pos, rope_pos, win_seq.
    if (h2d_sync_ptr_ && h2d_sync_ptr_->inputs_recorded && h2d_sync_ptr_->inputs_ev) {
        cudaEventSynchronize(static_cast<cudaEvent_t>(h2d_sync_ptr_->inputs_ev));  // sync-ok: guard pinned input reuse
        h2d_sync_ptr_->inputs_recorded = false;
    }
    const uint32_t win_seq = model_.next_doorbell_win_seq();
    const int32_t rbase = (rope_base >= 0) ? rope_base : static_cast<int32_t>(pos);
    *h_pos_ = static_cast<int32_t>(pos);
    *h_rope_pos_ = rbase;
    *h_win_id_ = win_seq;
    std::memcpy(h_flat_tokens_, tokens, static_cast<size_t>(T) * sizeof(int32_t));
    if (save_cap && d_win_pos3_ && T <= kMaxBatchRows) {
        for (int i = 0; i < T; ++i) {
            h_mrope_pos_[i * 3 + 0] = rbase + i;
            h_mrope_pos_[i * 3 + 1] = rbase + i;
            h_mrope_pos_[i * 3 + 2] = rbase + i;
        }
    }

    cudaMemcpyAsync(d_pos_, h_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, cu);
    cudaMemcpyAsync(d_rope_pos_, h_rope_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, cu);
    cudaMemcpyAsync(d_win_id_, h_win_id_, sizeof(uint32_t), cudaMemcpyHostToDevice, cu);
    cudaMemcpyAsync(d_tokens_, h_flat_tokens_, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, cu);
    if (save_cap) {
        SegSpec seg{this, tokens, T, pos, rope_base, nullptr, nullptr};
        dfly_snapshot_window(seg, cu);
        if (d_win_pos3_ && T <= kMaxBatchRows) {
            cudaMemcpyAsync(d_win_pos3_, h_mrope_pos_, static_cast<size_t>(T) * 3 * sizeof(int32_t),
                            cudaMemcpyHostToDevice, cu);
        }
    }
    if (h2d_sync_ptr_ && h2d_sync_ptr_->inputs_ev) {
        cudaEventRecord(static_cast<cudaEvent_t>(h2d_sync_ptr_->inputs_ev), cu);
        h2d_sync_ptr_->inputs_recorded = true;
    }

    // Capture the 42-layer decode graph on first hit for this (T, ctx_bucket, save_cap, need_logits) key.
    void*& graph_slot = decode_graphs_[T][ctx_bucket][cap_idx][log_idx];
    if (!graph_slot) {
        const bool use_l2 = moengine::core::diagnostics().hy4_l2_prefetch;
        cudaGraph_t graph = nullptr;
        cudaError_t ce = cudaStreamBeginCapture(cu, cudaStreamCaptureModeThreadLocal);
        if (ce == cudaSuccess) {
            record_decode_doorbell_body(T, ctx_bucket, save_cap, need_logits, use_l2);
            ce = cudaStreamEndCapture(cu, &graph);
            if (ce == cudaSuccess && graph != nullptr) {
                cudaGraphExec_t exec = nullptr;
                ce = cudaGraphInstantiate(&exec, graph, 0);
                if (ce == cudaSuccess) {
                    graph_slot = exec;
                } else {
                    moengine::log::warn("moengine hy4flash",
                                        "decode CUDA graph instantiate failed (T=%d bucket=%d): %s; falling back to eager",
                                        T, ctx_bucket, cudaGetErrorString(ce));
                }
                cudaGraphDestroy(graph);
            } else {
                moengine::log::warn("moengine hy4flash",
                                    "decode CUDA graph capture failed (T=%d bucket=%d): %s; falling back to eager",
                                    T, ctx_bucket, cudaGetErrorString(ce));
            }
        } else {
            moengine::log::warn("moengine hy4flash",
                                "decode CUDA graph begin capture failed (T=%d bucket=%d): %s; falling back to eager",
                                T, ctx_bucket, cudaGetErrorString(ce));
        }
        if (!graph_slot) {
            (void) cudaGetLastError();
            graph_capture_failed_[T][ctx_bucket][cap_idx][log_idx] = true;
            SegSpec seg{this, tokens, T, pos, rope_base, nullptr, nullptr};
            return run_segments(&seg, 1, need_logits);
        }
    }

    // Launch captured 42-layer graph, mark compute-read fence for post-step promotions, and flush GPU queue immediately!
    const cudaError_t launch_err = cudaGraphLaunch(static_cast<cudaGraphExec_t>(graph_slot), cu);
    if (launch_err != cudaSuccess) {
        return {model::Status::Error,
                std::string("hy4flash: cudaGraphLaunch failed: ") + cudaGetErrorString(launch_err)};
    }
    model_.mark_compute_read(cu);
    (void) cudaStreamQuery(cu);

    // Service all 41 MoE doorbells on the CPU AVX-VNNI pool in lock-step parallel with the GPU!
    const int n_moe = m.n_moe_layers;
    if (n_moe > 0) {
        const auto& fmt = model_.cpu_expert_fmt();
        const size_t act_stride = (fmt.act_bytes + 63u) & ~63u;
        const int K = m.num_experts_per_tok;
        const int latent = m.routed_expert_hidden_size;
        const uint64_t layer_b = model_.host_expert_layer_bytes();
        const uint64_t blob_b = model_.host_expert_blob_bytes();
        auto& sc = *moe_scratch_ptr_;
        struct PromoCand {
            uint16_t freq;
            int moe_idx;
            int eid;
        };
        PromoCand pending_promos[kernels::kHy4DoorbellMaxLayers];
        int n_promos = 0;

        for (int moe_idx = 0; moe_idx < n_moe; ++moe_idx) {
            kernels::Hy4DoorbellLayer* lay = &h_doorbell_->layers[moe_idx];
            uint32_t seq_val = 0;
            uint32_t spins = 0;
            for (;;) {
                seq_val = doorbell_host_seq_load(lay);
                if ((seq_val >> 8) == win_seq) break;
                if (std::atomic_ref<uint32_t>(h_doorbell_->abort_flag).load(std::memory_order_acquire) != 0u) {
                    return {model::Status::Error, "hy4flash: decode doorbell aborted"};
                }
                if ((++spins & 0x3ffffu) == 0u) {
                    const cudaError_t qerr = cudaStreamQuery(cu);
                    if (qerr != cudaSuccess && qerr != cudaErrorNotReady) {
                        return {model::Status::Error,
                                std::string("hy4flash: decode doorbell stream error: ") + cudaGetErrorString(qerr)};
                    }
                }
                moengine::platform::cpu_relax();
            }

            const uint32_t hit_ng = lay->hit_ng;
            for (uint32_t g = 0; g < hit_ng; ++g) {
                vcache.touch_hit(moe_idx, lay->hit_eids[g], 1);
            }

            const int miss_ng = static_cast<int>(seq_val & 0xffu);
            if (miss_ng > 0) {
                const uint8_t* host_layer = model_.host_expert_arena() + static_cast<uint64_t>(moe_idx) * layer_b;
                std::fill_n(sc.tok_need_cpu.data(), T, static_cast<uint8_t>(0));
                sc.pool_jobs.clear();
                int slot_to_row[kernels::kHy4DoorbellMaxPairs];
                float slot_weight[kernels::kHy4DoorbellMaxPairs];
                const int n_pairs = T * K;
                for (int p = 0; p < n_pairs; ++p) slot_to_row[p] = -1;

                uint16_t best_freq = 0;
                int best_eid = -1;
                int cpu_row = 0;
                for (int g = 0; g < miss_ng; ++g) {
                    const int eid = lay->miss_eids[g];
                    const uint16_t freq = vcache.note_miss(moe_idx, eid);
                    if (vcache.active_slots() > 0 && freq >= 2u && freq > best_freq) {
                        best_freq = freq;
                        best_eid = eid;
                    }
                    const int p0 = lay->miss_offsets[g];
                    const int p1 = lay->miss_offsets[g + 1];
                    const uint8_t* blob = host_layer + static_cast<uint64_t>(eid) * blob_b;
                    for (int off = p0; off < p1; off += moengine::kernels::cpu::MAXT) {
                        moengine::kernels::cpu::ExpertJobMulti pj;
                        pj.blob = blob;
                        pj.nt = std::min(moengine::kernels::cpu::MAXT, p1 - off);
                        for (int r = 0; r < pj.nt; ++r) {
                            const int tk = lay->miss_tokens[off + r];
                            const int slot = lay->miss_slots[off + r];
                            sc.tok_need_cpu[static_cast<size_t>(tk)] = 1;
                            slot_to_row[slot] = cpu_row;
                            slot_weight[slot] = lay->miss_weights[off + r];
                            pj.nact[r] = sc.act_buf.data() + static_cast<size_t>(tk) * act_stride;
                            pj.out[r] = sc.doorbell_cpu_slots.data() +
                                        static_cast<size_t>(cpu_row) * static_cast<size_t>(latent);
                            ++cpu_row;
                        }
                        sc.pool_jobs.push_back(pj);
                    }
                }
                for (int t = 0; t < T; ++t) {
                    if (sc.tok_need_cpu[static_cast<size_t>(t)]) {
                        moengine::kernels::cpu::native_quant_act(
                            fmt, lay->latent_in + static_cast<size_t>(t) * static_cast<size_t>(latent),
                            sc.act_buf.data() + static_cast<size_t>(t) * act_stride);
                    }
                }
                if (!sc.pool_jobs.empty()) {
                    cpu_pool_ptr_->run_split_multi_native(fmt, sc.pool_jobs.data(),
                                                          static_cast<int>(sc.pool_jobs.size()));
                }
                // Sum CPU miss outputs per token in exact ascending k order into the single [T, latent] mapped buffer.
                for (int t = 0; t < T; ++t) {
                    float* dst = lay->latent_cpu + static_cast<size_t>(t) * static_cast<size_t>(latent);
                    bool first = true;
                    for (int k = 0; k < K; ++k) {
                        const int slot = t * K + k;
                        const int row = slot_to_row[slot];
                        if (row < 0) continue;
                        const float w = slot_weight[slot];
                        const float* src = sc.doorbell_cpu_slots.data() +
                                           static_cast<size_t>(row) * static_cast<size_t>(latent);
                        if (first) {
                            for (int d = 0; d < latent; ++d) dst[d] = w * src[d];
                            first = false;
                        } else {
                            for (int d = 0; d < latent; ++d) dst[d] = std::fmaf(w, src[d], dst[d]);
                        }
                    }
                    if (first) std::memset(dst, 0, static_cast<size_t>(latent) * sizeof(float));
                }
                doorbell_host_done_store(lay, win_seq);
                if (best_eid >= 0) {
                    // Overlap promotion on dma_stream_ immediately by evicting only cold slots from already-completed
                    // layers (< moe_idx); defer layer 0 or any unpromoted layer to post-step.
                    if (!model_.promote_expert_completed_async(moe_idx, best_eid)) {
                        pending_promos[n_promos++] = {best_freq, moe_idx, best_eid};
                    }
                }
            }
        }

        // Promote up to 2 deferred early-layer hot misses post-step when dma_stream_ is idle.
        constexpr int kMaxDoorbellPromosPerStep = 2;
        if (n_promos > 0 && !model_.dma_busy()) {
            std::sort(pending_promos, pending_promos + n_promos, [](const PromoCand& a, const PromoCand& b) {
                return a.freq > b.freq;
            });
            const int take = std::min(n_promos, kMaxDoorbellPromosPerStep);
            for (int i = 0; i < take; ++i) {
                model_.promote_expert_async(pending_promos[i].moe_idx, pending_promos[i].eid);
            }
        }
    }

    engram_state_.advance(tokens, T, pos + T, m.engram_pad_id);
    if (need_logits && save_cap && d_cap_hidden_) {
        cap_valid_ = true;
    }
    vcache.note_tokens(T);
    return {};
}


}  // namespace moengine::models::hy4flash
