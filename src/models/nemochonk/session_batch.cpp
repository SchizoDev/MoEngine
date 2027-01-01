// src/models/nemochonk/session_batch.cpp - NemochonkSession multi-slot continuous batching and decode_kept.
#include "models/nemochonk/session_internal.hpp"

namespace moengine::models::nemochonk {

bool NemochonkSession::batch_ready() const {
    const auto& m = model_.meta();
    const char* reason = nullptr;
    if (model_.expert_cache().d_expert_table() == nullptr) reason = "d_expert_table is null";
    else if (h_doorbell_ == nullptr) reason = "h_doorbell_ is null";
    else if (!m.shortcut_moe) reason = "shortcut_moe is false";
    else if (m.n_moe > kernels::kDoorbellMaxLayers) reason = "n_moe > kDoorbellMaxLayers";
    else if (m.expert_latent_dim > kernels::kDoorbellMaxLatentDim) reason = "expert_latent_dim > kDoorbellMaxLatentDim";
    else if (m.num_experts_per_tok > 32) reason = "num_experts_per_tok > 32";
    else if (kMaxBatchRows * m.num_experts_per_tok > kernels::kDoorbellMaxPairs)
        reason = "kMaxBatchRows * num_experts_per_tok > kDoorbellMaxPairs";
    if (reason != nullptr) {
        static std::atomic<bool> logged_once{false};
        if (!logged_once.exchange(true, std::memory_order_relaxed)) {
            moengine::log::info("moengine nemochonk",
                                "batch_ready()=false (falling back to serial decode): %s", reason);
        }
        return false;
    }
    return true;
}

bool NemochonkSession::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (r.n_tokens <= 0 || r.n_tokens > logit_rows_) {
        err = "invalid batch segment size";
        return false;
    }
    if (!ensure_kv_capacity(r.pos + r.n_tokens)) {
        err = "elastic KV grow failed";
        return false;
    }
    if (mtp_pending_T_ > 0 && last_window_pos_ >= 0) {
        settle_mtp_pending(static_cast<int>(r.pos - last_window_pos_));
    }
    if (dflash2_pending_T_ > 0 && last_window_pos_ >= 0) {
        settle_dflash2_pending(static_cast<int>(r.pos - last_window_pos_));
    }
    if (r.pos == 0) reset_state();
    return true;
}

bool NemochonkSession::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key,
                                   std::string& err) {
    const auto& m = model_.meta();
    const int R = v.w.rows;
    const int n = v.n;
    if (n <= 0 || n > kMaxBatchSegs || R <= 0 || R > kMaxBatchRows) {
        err = "batch geometry exceeds kMaxBatchRows/kMaxBatchSegs";
        return false;
    }
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    cudaEvent_t copy_ev = static_cast<cudaEvent_t>(copy_event_);

    auto& cache = model_.expert_cache();
    auto& promo = model_.expert_promo();
    if (promo.promo_pending) {
        cudaStreamWaitEvent(cu, copy_ev, 0);
        promo.promo_pending = false;
    }
    batch_host_kv_mask_ = 0u;
    for (int i = 0; i < n; ++i) {
        const auto* si = static_cast<const NemochonkSession*>(v.ss[i]);
        if (si->kv_on_host_) batch_host_kv_mask_ |= (1u << i);
    }
    // Ensure host-KV VRAM staging BEFORE syncing d_expert_table_ so any expert-cache slots shed by
    // lend_vram_for_kv() are reflected in the device table before the batch graph reads it.
    const bool has_host_stage = (batch_host_kv_mask_ != 0u) && (ensure_host_kv_staging() != nullptr);
    cache.sync_device_table(stream_);

    batch_win_seq_ = model_.next_doorbell_win_seq();
    *h_win_id_ = batch_win_seq_;
    cudaMemcpyAsync(d_win_id_, h_win_id_, sizeof(uint32_t), cudaMemcpyHostToDevice, cu);

    std::memcpy(h_emb_tok_, v.w.tokens.data(), static_cast<size_t>(R) * sizeof(int32_t));
    cudaMemcpyAsync(d_emb_tok_, h_emb_tok_, static_cast<size_t>(R) * sizeof(int32_t), cudaMemcpyHostToDevice, cu);

    batch_graph_key_.clear();
    batch_graph_key_.reserve(static_cast<size_t>(n) * 4 + 2);
    batch_graph_key_.push_back(static_cast<uint64_t>(n));
    batch_graph_key_.push_back(static_cast<uint64_t>(R));
    for (int i = 0; i < n; ++i) {
        const auto& seg = v.w.segs[static_cast<size_t>(i)];
        const auto& r = v.reqs[i];
        h_seg_pos_[i] = static_cast<int32_t>(r.pos);
        const auto* si = static_cast<const NemochonkSession*>(v.ss[i]);
        const bool save_snaps_i = (seg.rows > 1 || r.row_tokens != nullptr) && seg.rows <= kMaxSpecWindow &&
                                  si->gdp_rec_in_ != nullptr;
        const int bucket_i = decode_ctx_bucket(r.pos + seg.rows, m.dsa_topk);
        batch_seg_save_snaps_[i] = save_snaps_i;
        batch_seg_buckets_[i] = bucket_i;
        h_batch_row0_[i] = seg.row0;
        h_batch_keep_ssm_[i] = save_snaps_i ? 1 : 0;
        for (int r_idx = 0; r_idx < seg.rows; ++r_idx) {
            h_slot_of_row_[seg.row0 + r_idx] = si->slot_id_;
        }
        batch_graph_key_.push_back(static_cast<uint64_t>(seg.rows));
        batch_graph_key_.push_back(static_cast<uint64_t>(save_snaps_i ? 1 : 0));
        batch_graph_key_.push_back(static_cast<uint64_t>(bucket_i));
    }
    h_batch_row0_[n] = R;
    const int q_dim = m.gdp_n_qk_heads * m.gdp_qk_head_dim;
    const int k_dim = m.gdp_n_qk_heads * m.gdp_num_householder * m.gdp_qk_head_dim;
    const int v_dim = m.gdp_n_v_heads * m.gdp_num_householder * m.gdp_v_head_dim;
    const int gdp_ch = q_dim + k_dim + v_dim;
    const size_t conv_layer_elems = static_cast<size_t>(gdp_ch) * (m.gdp_conv_kernel - 1);
    const size_t ssm_layer_elems =
        static_cast<size_t>(m.gdp_n_v_heads) * m.gdp_v_head_dim * m.gdp_qk_head_dim;
    for (int l = 0; l < m.n_gdp; ++l) {
        const size_t layer_base = static_cast<size_t>(l) * kMaxBatchSegs;
        for (int i = 0; i < n; ++i) {
            const auto* si = static_cast<const NemochonkSession*>(v.ss[i]);
            const size_t idx = layer_base + static_cast<size_t>(i);
            h_gdp_conv_state_ptrs_[idx] = si->gdp_conv_state_ + static_cast<size_t>(l) * conv_layer_elems;
            h_gdp_ssm_state_ptrs_[idx] = si->gdp_ssm_state_ + static_cast<size_t>(l) * ssm_layer_elems;
            if (batch_seg_save_snaps_[i]) {
                h_gdp_rec_in_ptrs_[idx] = si->gdp_rec_in_ + static_cast<size_t>(l) * kMaxSpecWindow * gdp_ch;
                h_gdp_rec_decay_ptrs_[idx] =
                    si->gdp_rec_decay_ + static_cast<size_t>(l) * kMaxSpecWindow * m.gdp_n_v_heads;
                h_gdp_rec_beta_ptrs_[idx] = si->gdp_rec_beta_ + static_cast<size_t>(l) * kMaxSpecWindow *
                                                                      m.gdp_n_v_heads * m.gdp_num_householder;
            } else {
                h_gdp_rec_in_ptrs_[idx] = nullptr;
                h_gdp_rec_decay_ptrs_[idx] = nullptr;
                h_gdp_rec_beta_ptrs_[idx] = nullptr;
            }
        }
    }
    batch_graph_key_.push_back(static_cast<uint64_t>(batch_host_kv_mask_) | (has_host_stage ? (1ull << 32) : 0ull));
    for (int l = 0; l < m.n_dsa; ++l) {
        const size_t layer_base = static_cast<size_t>(l) * kMaxBatchSegs;
        for (int i = 0; i < n; ++i) {
            const auto* si = static_cast<const NemochonkSession*>(v.ss[i]);
            const size_t idx = layer_base + static_cast<size_t>(i);
            h_dsa_idx_k_ptrs_[idx] = si->dsa_idx_k_arrays_[static_cast<size_t>(l)].data();
            h_dsa_kv_ptrs_[idx] = si->dsa_kv_data(l);
        }
    }
    cudaMemcpyAsync(d_seg_pos_, h_seg_pos_, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, cu);
    if (cudaMemcpyAsync(batch_ptr_tables_dev_, batch_ptr_tables_host_, batch_ptr_tables_bytes_,
                        cudaMemcpyHostToDevice, cu) != cudaSuccess) {
        (void) cudaGetLastError();
        if (cudaStreamSynchronize(cu) != cudaSuccess) (void) cudaGetLastError();
        err = "nemochonk: batch pointer table upload failed";
        return false;
    }
    key = batch_graph_key_;
    return true;
}

void NemochonkSession::record_decode_batch_body(const model::BatchView& v) {
    const auto& m = model_.meta();
    const int R = v.w.rows;
    const int n = v.n;
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    const moengine::kernels::PdlScope pdl(true, true);
    kernels::wide_residual_init_gather(model_.tok_embeddings_device(), d_emb_tok_, d_streams_, R, m.dim, m.vocab_size,
                                       m.num_residuals, stream_);

    const int q_dim = m.gdp_n_qk_heads * m.gdp_qk_head_dim;
    const int k_dim = m.gdp_n_qk_heads * m.gdp_num_householder * m.gdp_qk_head_dim;
    const int v_dim = m.gdp_n_v_heads * m.gdp_num_householder * m.gdp_v_head_dim;
    const int gdp_ch = q_dim + k_dim + v_dim;
    const int max_groups = R * m.num_experts_per_tok;
    const void* const* d_tbl = model_.expert_cache().d_expert_table_void();

    bool any_dsa_topk = false;
    int seg_max_keys[kMaxBatchSegs] = {};
    for (int i = 0; i < n; ++i) {
        seg_max_keys[i] = decode_ctx_bucket_max_keys(batch_seg_buckets_[i], m.dsa_topk, max_ctx_);
        if (seg_max_keys[i] > m.dsa_topk) any_dsa_topk = true;
    }

    for (const auto& bw : model_.blocks()) {
        const bool is_moe = (bw.spec.ffn == load::FfnKind::Moe && m.shortcut_moe);
        const bool fork_moe = is_moe && bw.moe.gate.bf16 && bw.moe.down_proj.bf16 && fork_moe_ok_;
        cudaEvent_t moe_join_ev = nullptr;
        if (is_moe) {
            kernels::wide_residual_read_rmsnorm(d_streams_, bw.moe.shortcut_read_logit, bw.moe.shortcut_norm,
                                                d_shortcut_normed_, R, m.dim, m.num_residuals, m.norm_eps, stream_,
                                                m.residual_in_fp32);
            cudaStream_t side = static_cast<cudaStream_t>(side_stream_);
            std::unique_ptr<moengine::kernels::PdlScope> side_pdl;
            if (fork_moe) {
                cudaEventRecord(static_cast<cudaEvent_t>(side_fork_ev_), cu);
                cudaStreamWaitEvent(side, static_cast<cudaEvent_t>(side_fork_ev_), 0);
                std::swap(stream_, side_stream_);
                on_side_stream_ = true;
                side_pdl = std::make_unique<moengine::kernels::PdlScope>(true, true);
            }
            dense_linear2(d_shortcut_normed_, bw.moe.gate, d_router_logits_, m.num_experts, bw.moe.down_proj,
                          d_latent_in_, m.expert_latent_dim, R);
            const auto* xf_moe = model_.xform();
            if (xf_moe != nullptr && (xf_moe->has_moe_route_score_bias() || xf_moe->has_moe_route_post_topk())) [[unlikely]] {
                MoERouteViewDev rv{};
                rv.router_logits = d_router_logits_;
                rv.router_bias = bw.moe.router_biases;
                rv.d_expert_table = reinterpret_cast<const void* const*>(d_tbl);
                rv.moe_idx = bw.spec.moe_idx;
                rv.topk_ids = d_router_ids_;
                rv.topk_weights = d_router_w_;
                rv.n_tokens = R;
                rv.n_experts = m.num_experts;
                rv.top_k = m.num_experts_per_tok;
                rv.routed_scale = m.routed_scale;
                rv.layer = bw.spec.block_idx;
                const auto slot = on_side_stream_ ? plugins::StreamSlot::Side : plugins::StreamSlot::Main;
                if (xf_moe->has_moe_route_score_bias()) {
                    (void) xf_moe->moe_route_score_bias(rv, slot, static_cast<cudaStream_t>(stream_));
                }
                kernels::sigmoid_bias_topk_router(d_router_logits_, bw.moe.router_biases, d_router_ids_, d_router_w_, R,
                                                  m.num_experts, m.num_experts_per_tok, m.routed_scale, stream_);
                if (xf_moe->has_moe_route_post_topk()) {
                    (void) xf_moe->moe_route_post_topk(rv, slot, static_cast<cudaStream_t>(stream_));
                }
            } else {
                kernels::sigmoid_bias_topk_router(d_router_logits_, bw.moe.router_biases, d_router_ids_, d_router_w_, R,
                                                  m.num_experts, m.num_experts_per_tok, m.routed_scale, stream_);
            }
            kernels::doorbell_plan_and_ring(d_router_ids_, d_router_w_, d_latent_in_, d_tbl, bw.spec.moe_idx,
                                            m.num_experts, R, m.num_experts_per_tok, m.expert_latent_dim, d_win_id_,
                                            d_grp_blobs_, d_grp_offsets_, d_grp_tokens_, d_grp_slots_,
                                            d_grp_weights_, d_hit_ng_, d_doorbell_, stream_);
            auto* x_act = static_cast<moengine::kernels::Mxfp4ActBlock32*>(d_x_mx8_);
            auto* h_fp32 = static_cast<float*>(d_h_mx8_);
            moengine::kernels::mxfp4_act_quantize(d_latent_in_, x_act, R, m.expert_latent_dim, stream_);
            cudaMemsetAsync(d_prefill_slots_, 0,
                            static_cast<size_t>(max_groups) * m.expert_latent_dim * sizeof(float),
                            static_cast<cudaStream_t>(stream_));
            moengine::kernels::mxfp4_expert_w1_grouped_fp32(x_act, d_grp_blobs_, d_grp_offsets_, d_grp_tokens_, h_fp32,
                                                            m.expert_latent_dim, m.expert_hidden_dim,
                                                            m.squared_relu_clamp, max_groups, d_hit_ng_, stream_,
                                                            d_w2_nz_mask_);
            moengine::kernels::mxfp4_expert_w2_colmajor_sparse(h_fp32, d_grp_blobs_, d_grp_offsets_, d_grp_tokens_,
                                                               d_grp_weights_, d_latent_out_, m.expert_latent_dim,
                                                               m.expert_hidden_dim, max_groups, d_hit_ng_, d_grp_slots_,
                                                               d_prefill_slots_, stream_, d_w2_nz_mask_);
            if (fork_moe) {
                side_pdl.reset();
                on_side_stream_ = false;
                std::swap(stream_, side_stream_);
                cudaEventRecord(static_cast<cudaEvent_t>(side_join_ev_), side);
                moe_join_ev = static_cast<cudaEvent_t>(side_join_ev_);
            }
        }

        // Mixer: dense projections run across all R rows in one pass; stateful GDP/DSA ops operate per segment.
        kernels::wide_residual_read_rmsnorm(d_streams_, bw.attn_conn.read_logit, bw.attn_norm, d_normed_, R, m.dim,
                                            m.num_residuals, m.norm_eps, stream_, m.residual_in_fp32);
        if (bw.spec.mixer == load::MixerKind::Gdp) {
            const uint64_t b0 = static_cast<uint64_t>(bw.gdp.wq.rows) * static_cast<uint64_t>(bw.gdp.wq.cols / 128) * 132ull;
            const uint64_t b1 = static_cast<uint64_t>(bw.gdp.wk.rows) * static_cast<uint64_t>(bw.gdp.wk.cols / 128) * 132ull;
            if (!bw.gdp.wq.bf16 && !bw.gdp.wk.bf16 && !bw.gdp.wv.bf16 && !bw.gdp.wo_gate.bf16 &&
                bw.gdp.wk.planes == bw.gdp.wq.planes + b0 && bw.gdp.wv.planes == bw.gdp.wk.planes + b1 &&
                bw.gdp.wq.cols == bw.gdp.wo_gate.cols) {
                DenseMatrix qkv_mat = bw.gdp.wq;
                qkv_mat.rows = gdp_ch;
                dense_linear2(d_normed_, qkv_mat, d_gdp_qkv_in_, gdp_ch, bw.gdp.wo_gate, d_gdp_gate_,
                              bw.gdp.wo_gate.rows, R);
            } else {
                dense_linear3(d_normed_, bw.gdp.wq, d_gdp_qkv_in_, gdp_ch, bw.gdp.wk, d_gdp_qkv_in_ + q_dim, gdp_ch,
                              bw.gdp.wv, d_gdp_qkv_in_ + q_dim + k_dim, gdp_ch, R);
                dense_linear_packed(d_normed_, bw.gdp.wo_gate, d_gdp_gate_, R);
            }
            bf16_tiny_linear(d_normed_, bw.gdp.w_decay, d_gdp_decay_, R, m.dim, m.gdp_n_v_heads, stream_);
            bf16_tiny_linear(d_normed_, bw.gdp.w_beta, d_gdp_beta_, R, m.dim, m.gdp_n_v_heads * m.gdp_num_householder,
                             stream_);

            const int gdp_idx = bw.spec.gdp_idx;
            const size_t gdp_layer_base = static_cast<size_t>(gdp_idx) * kMaxBatchSegs;

            kernels::GdpSegPtrTable segs{};
            segs.n = n;
            segs.row0 = d_batch_row0_;
            segs.keep_ssm = d_batch_keep_ssm_;
            segs.conv_state = d_gdp_conv_state_ptrs_ + gdp_layer_base;
            segs.ssm_state = d_gdp_ssm_state_ptrs_ + gdp_layer_base;
            segs.rec_in = d_gdp_rec_in_ptrs_ + gdp_layer_base;

            kernels::gdp_record_decay_beta_segs(
                d_gdp_decay_, d_gdp_beta_, d_gdp_rec_decay_ptrs_ + gdp_layer_base,
                d_gdp_rec_beta_ptrs_ + gdp_layer_base, d_batch_row0_, n, m.gdp_n_v_heads,
                m.gdp_num_householder, stream_);

            kernels::gdp_conv1d_silu_segs_ptrs(segs, d_gdp_qkv_in_, bw.gdp.conv_w, d_gdp_qkv_out_, gdp_ch,
                                               m.gdp_conv_kernel, stream_, model_.bf16_conv_state());
            const float* gdp_prep = nullptr;
            if (m.gdp_qk_head_dim == 128 && m.gdp_num_householder <= 4 && d_gdp_prep_) {
                kernels::gdp_prep(d_gdp_qkv_out_, d_gdp_decay_, d_gdp_beta_, bw.gdp.a_log, bw.gdp.dt_bias, d_gdp_prep_,
                                  R, m.gdp_n_v_heads, m.gdp_qk_head_dim, m.gdp_v_head_dim, m.gdp_num_householder,
                                  stream_);
                gdp_prep = d_gdp_prep_;
            }
            kernels::gdp_recurrence_segs_ptrs(segs, d_gdp_qkv_out_, d_gdp_decay_, d_gdp_beta_, bw.gdp.a_log,
                                              bw.gdp.dt_bias, d_gdp_y_, m.gdp_n_v_heads, m.gdp_qk_head_dim,
                                              m.gdp_v_head_dim, m.gdp_num_householder, stream_, gdp_prep);

            kernels::gdp_gated_rmsnorm(d_gdp_y_, d_gdp_gate_, bw.gdp.o_norm, d_gdp_ynorm_, R, m.gdp_n_v_heads,
                                       m.gdp_v_head_dim, m.norm_eps, stream_);
            dense_linear(d_gdp_ynorm_, bw.gdp.wo, d_mixer_out_, R);
        } else {
            dense_linear3(d_normed_, bw.dsa.wq, d_dsa_q_, m.n_heads * m.head_dim, bw.dsa.wk, d_dsa_k_, m.head_dim,
                          bw.dsa.wv, d_dsa_v_, m.head_dim, R);
            if (bw.spec.has_indexer) {
                dense_linear_packed(d_normed_, bw.dsa.idx_wk, d_idx_k_, R);
                indexer_layernorm(d_idx_k_, bw.dsa.idx_k_norm_w, bw.dsa.idx_k_norm_b, R, m.dsa_head_dim, m.dsa_norm_eps,
                                  d_idx_k_norm_, stream_);
                if (any_dsa_topk) {
                    indexer_layernorm(d_normed_, bw.dsa.idx_q_norm_w, bw.dsa.idx_q_norm_b, R, m.dim, m.dsa_norm_eps,
                                      d_idx_q_in_, stream_);
                    dense_linear(d_idx_q_in_, bw.dsa.idx_wq, d_idx_q_, R);
                    bf16_tiny_linear(d_normed_, bw.dsa.idx_w_proj, d_idx_w_, R, m.dim, m.dsa_n_heads, stream_);
                }
            }
            const size_t dsa_idx = static_cast<size_t>(bw.spec.dsa_idx);
            const size_t q_stride = static_cast<size_t>(m.n_heads) * m.head_dim;
            const size_t kv_stride = static_cast<size_t>(m.head_dim);
            const size_t idx_q_stride = static_cast<size_t>(m.dsa_n_heads) * m.dsa_head_dim;
            const size_t idx_k_stride = static_cast<size_t>(m.dsa_head_dim);
            const size_t idx_w_stride = static_cast<size_t>(m.dsa_n_heads);
            const auto main_idx_fmt = model_.main_idx_bf16() ? kernels::IdxFmt::Bf16 : kernels::IdxFmt::Fp8;
            const auto main_kv_fmt = model_.main_kv_bf16() ? kernels::KvFmt::Bf16 : kernels::KvFmt::Fp8;
            const size_t dsa_ptr_base = dsa_idx * kMaxBatchSegs;
            const bool batched_dsa = (m.head_dim == 256 && m.n_heads <= 16 && d_dsa_mqa_scratch_ != nullptr);
            if (batched_dsa) {
                if (bw.spec.has_indexer) {
                    kernels::DsaSegTable idx_segs{
                        .n = n,
                        .row0 = d_batch_row0_,
                        .pos = d_seg_pos_,
                        .caches = d_dsa_idx_k_ptrs_ + dsa_ptr_base,
                    };
                    kernels::dsa_indexer_append_causal_segs(d_idx_k_norm_, idx_segs, R, d_topk_idx_, d_topk_cnt_,
                                                            m.dsa_head_dim, m.dsa_topk, stream_, main_idx_fmt,
                                                            m.dsa_idx_k_amax_floor);
                    if (any_dsa_topk) {
                        for (int i = 0; i < n; ++i) {
                            if (seg_max_keys[i] <= m.dsa_topk) continue;
                            const int r0 = v.w.segs[static_cast<size_t>(i)].row0;
                            const int Ti = v.w.segs[static_cast<size_t>(i)].rows;
                            kernels::dsa_indexer_topk_only_dpos_ptrs(
                                d_idx_q_ + static_cast<size_t>(r0) * idx_q_stride,
                                d_idx_w_ + static_cast<size_t>(r0) * idx_w_stride,
                                d_dsa_idx_k_ptrs_ + dsa_ptr_base + static_cast<size_t>(i), d_idx_scores_, d_dsa_sel_,
                                d_topk_idx_ + static_cast<size_t>(r0) * m.dsa_topk, Ti, d_seg_pos_ + i,
                                seg_max_keys[i], static_cast<int>(max_ctx_), m.dsa_n_heads, m.dsa_head_dim,
                                m.dsa_topk, stream_, main_idx_fmt, m.dsa_idx_q_amax_floor);
                        }
                    }
                }
                kernels::DsaSegTable kv_segs{
                    .n = n,
                    .row0 = d_batch_row0_,
                    .pos = d_seg_pos_,
                    .caches = d_dsa_kv_ptrs_ + dsa_ptr_base,
                };
                NemochonkSession* stage_owner = shared_owner_ ? shared_owner_ : this;
                const kernels::DsaHostKvStage* host_stage =
                    (batch_host_kv_mask_ != 0u && stage_owner->host_kv_stage_.kv != nullptr)
                        ? &stage_owner->host_kv_stage_
                        : nullptr;
                kernels::dsa_sparse_mqa_segs(d_dsa_q_, d_dsa_k_, d_dsa_v_, kv_segs, R, main_kv_fmt, d_topk_idx_,
                                             d_topk_cnt_, d_dsa_out_, d_dsa_mqa_scratch_, m.n_heads, m.head_dim,
                                             m.dsa_topk, stream_, m.dsa_fp8_kv_scale_floor, host_stage,
                                             batch_host_kv_mask_);
            } else {
                for (int i = 0; i < n; ++i) {
                    const int r0 = v.w.segs[static_cast<size_t>(i)].row0;
                    const int Ti = v.w.segs[static_cast<size_t>(i)].rows;
                    const int32_t* d_pos_i = d_seg_pos_ + i;
                    const size_t seg_slot = dsa_ptr_base + static_cast<size_t>(i);
                    if (bw.spec.has_indexer) {
                        uint8_t** idx_k_slot = d_dsa_idx_k_ptrs_ + seg_slot;
                        if (seg_max_keys[i] <= m.dsa_topk) {
                            kernels::dsa_indexer_append_causal_dpos_ptrs(
                                d_idx_k_norm_ + static_cast<size_t>(r0) * idx_k_stride, idx_k_slot, d_topk_idx_,
                                d_topk_cnt_, Ti, d_pos_i, m.dsa_head_dim, m.dsa_topk, stream_, main_idx_fmt,
                                m.dsa_idx_k_amax_floor);
                        } else {
                            kernels::dsa_indexer_append_and_topk_dpos_ptrs(
                                d_idx_q_ + static_cast<size_t>(r0) * idx_q_stride,
                                d_idx_k_norm_ + static_cast<size_t>(r0) * idx_k_stride,
                                d_idx_w_ + static_cast<size_t>(r0) * idx_w_stride, idx_k_slot, d_idx_scores_, d_dsa_sel_,
                                d_topk_idx_, d_topk_cnt_, Ti, d_pos_i, seg_max_keys[i], static_cast<int>(max_ctx_),
                                m.dsa_n_heads, m.dsa_head_dim, m.dsa_topk, stream_, main_idx_fmt, m.dsa_idx_q_amax_floor,
                                m.dsa_idx_k_amax_floor);
                        }
                    }
                    uint8_t** kv_slot = d_dsa_kv_ptrs_ + seg_slot;
                    kernels::dsa_sparse_mqa_dpos_ptrs(d_dsa_q_ + static_cast<size_t>(r0) * q_stride,
                                                      d_dsa_k_ + static_cast<size_t>(r0) * kv_stride,
                                                      d_dsa_v_ + static_cast<size_t>(r0) * kv_stride, kv_slot,
                                                      main_kv_fmt, d_topk_idx_, d_topk_cnt_,
                                                      d_dsa_out_ + static_cast<size_t>(r0) * q_stride,
                                                      d_dsa_mqa_scratch_, Ti, d_pos_i, m.n_heads, m.head_dim,
                                                      m.dsa_topk, stream_, m.dsa_fp8_kv_scale_floor);
                }
            }
            dense_linear(d_dsa_out_, bw.dsa.wo, d_mixer_out_, R);
        }
        const bool steer_on = model_.any_steering_uploaded();
        if (steer_on) {
            kernels::steer_apply_rows(d_mixer_out_, R, m.dim, bw.spec.block_idx, d_slot_of_row_, -1,
                                      model_.d_slot_mods(), NemochonkModel::kMaxSteerSlots, model_.d_steer_bases(),
                                      NemochonkModel::kMaxSteerSets, stream_);
        }
        kernels::wide_residual_write(d_streams_, d_mixer_out_, nullptr, bw.attn_conn.write_logit,
                                     bw.attn_conn.retention_logit, m.wide_max_forget, R, m.dim, m.num_residuals,
                                     stream_);

        if (bw.spec.ffn != load::FfnKind::None) {
            kernels::wide_residual_read_rmsnorm(d_streams_, bw.ffn_conn.read_logit, bw.ffn_norm, d_normed_, R, m.dim,
                                                m.num_residuals, m.norm_eps, stream_, m.residual_in_fp32);
            if (bw.spec.ffn == load::FfnKind::Dense) {
                dense_linear(d_normed_, bw.dense.w1, d_dense_h_, R);
                kernels::clamped_relu2_inplace(d_dense_h_, static_cast<int64_t>(R) * m.hidden_dim,
                                               m.squared_relu_clamp, stream_);
                dense_linear(d_dense_h_, bw.dense.w2, d_ffn_out_, R);
                if (steer_on) {
                    kernels::steer_apply_rows(d_ffn_out_, R, m.dim, bw.spec.block_idx, d_slot_of_row_, -1,
                                              model_.d_slot_mods(), NemochonkModel::kMaxSteerSlots,
                                              model_.d_steer_bases(), NemochonkModel::kMaxSteerSets, stream_);
                }
                kernels::wide_residual_write(d_streams_, d_ffn_out_, nullptr, bw.ffn_conn.write_logit,
                                             bw.ffn_conn.retention_logit, m.wide_max_forget, R, m.dim, m.num_residuals,
                                             stream_);
            } else {
                const int shared_h = m.expert_hidden_dim * m.num_shared_experts;
                dense_linear(d_normed_, bw.moe.shared_w1, d_dense_h_, R);
                kernels::clamped_relu2_inplace(d_dense_h_, static_cast<int64_t>(R) * shared_h,
                                               m.squared_relu_clamp, stream_);
                dense_linear(d_dense_h_, bw.moe.shared_w2, d_shared_out_, R);

                if (moe_join_ev != nullptr) cudaStreamWaitEvent(cu, moe_join_ev, 0);
                kernels::doorbell_wait_combine_slots_norm(
                    d_doorbell_, bw.spec.moe_idx, d_prefill_slots_, d_router_w_,
                    bw.moe.routed_norm, R, m.expert_latent_dim, m.num_experts_per_tok, d_win_id_, m.norm_eps,
                    d_latent_norm_, stream_);
                dense_linear(d_latent_norm_, bw.moe.up_proj, d_ffn_out_, R);
                if (steer_on) {
                    moengine::kernels::add_scaled(d_ffn_out_, d_shared_out_, nullptr,
                                                  static_cast<int64_t>(R) * m.dim, stream_);
                    kernels::steer_apply_rows(d_ffn_out_, R, m.dim, bw.spec.block_idx, d_slot_of_row_, -1,
                                              model_.d_slot_mods(), NemochonkModel::kMaxSteerSlots,
                                              model_.d_steer_bases(), NemochonkModel::kMaxSteerSets, stream_);
                    kernels::wide_residual_write(d_streams_, d_ffn_out_, nullptr, bw.ffn_conn.write_logit,
                                                 bw.ffn_conn.retention_logit, m.wide_max_forget, R, m.dim,
                                                 m.num_residuals, stream_);
                } else {
                    kernels::wide_residual_write(d_streams_, d_ffn_out_, d_shared_out_, bw.ffn_conn.write_logit,
                                                 bw.ffn_conn.retention_logit, m.wide_max_forget, R, m.dim,
                                                 m.num_residuals, stream_);
                }
            }
        }
        if (model_.dflash2_enabled()) capture_dflash2_tap(bw, R, 0, cu);
    }

    kernels::wide_residual_read_rmsnorm(d_streams_, model_.final_read_logit(), model_.final_norm(), d_normed_, R, m.dim,
                                        m.num_residuals, m.norm_eps, stream_, m.residual_in_fp32);
    if (model_.mtp_enabled() && d_batch_last_hidden_) {
        cudaMemcpyAsync(d_batch_last_hidden_, d_normed_, static_cast<size_t>(R) * m.dim * sizeof(float),
                        cudaMemcpyDeviceToDevice, cu);
    }
    dense_linear(d_normed_, model_.output_weight(), d_batch_logits_, R);
}

bool NemochonkSession::batch_forward(const model::BatchView& v, std::string& err) {
    const auto& m = model_.meta();
    const int R = v.w.rows;
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);

    auto& sh = model_.batch_shared();
    core::CapturedGraph* g = sh.graphs.find(batch_graph_key_);
    if (g == nullptr) {
        uint8_t* seen = sh.seen.find(batch_graph_key_);
        if (seen == nullptr || *seen != model::BatchShared::kGraphless) {
            core::CapturedGraph fresh;
            std::string gerr;
            if (fresh.begin(cu, gerr)) {
                record_decode_batch_body(v);
                if (fresh.end(cu, gerr)) {
                    g = &sh.graphs.insert(batch_graph_key_, std::move(fresh));
                } else {
                    (void) cudaGetLastError();
                    sh.seen.insert(batch_graph_key_, uint8_t(model::BatchShared::kGraphless));
                    moengine::log::warn("moengine nemochonk",
                                        "batch CUDA graph capture failed (R=%d); disabling graph for this shape: %s",
                                        R, gerr.c_str());
                }
            } else {
                (void) cudaGetLastError();
                sh.seen.insert(batch_graph_key_, uint8_t(model::BatchShared::kGraphless));
                moengine::log::warn("moengine nemochonk",
                                    "batch CUDA graph begin failed (R=%d); disabling graph for this shape: %s",
                                    R, gerr.c_str());
            }
        }
    }

    if (g != nullptr) {
        if (!g->launch(cu, err)) {
            if (cudaStreamSynchronize(cu) != cudaSuccess) (void) cudaGetLastError();
            return false;
        }
    } else {
        record_decode_batch_body(v);
    }

    const uint64_t layer_bytes = model_.host_expert_layer_bytes();
    const uint64_t blob_bytes = m.expert_blob_bytes();
    const size_t w1_bytes = static_cast<size_t>(m.expert_w1_bytes());
    const int n_pairs = R * m.num_experts_per_tok;
    const uint32_t win_seq = batch_win_seq_;

    if (model_.expert_cache().all_resident()) {
        model_.expert_cache().hits += static_cast<uint64_t>(n_pairs) * static_cast<uint64_t>(m.n_moe);
    } else {
        for (int l = 0; l < m.n_moe; ++l) {
            auto* lay = &h_doorbell_->layers[l];
            uint32_t seq_val = 0;
            if (!doorbell_host_wait_seq(h_doorbell_, lay, win_seq, cu, "batch", l, seq_val, err)) {
                if (cudaStreamSynchronize(cu) != cudaSuccess) (void) cudaGetLastError();
                return false;
            }
            int miss_ng = static_cast<int>(seq_val & 0xffu);
            if (miss_ng > 0) {
                CpuExpertGroup groups[kernels::kDoorbellMaxPairs];
                int miss_pairs = lay->miss_offsets[miss_ng];
                for (int g_idx = 0; g_idx < miss_ng; ++g_idx) {
                    groups[g_idx] = {lay->miss_eids[g_idx], lay->miss_offsets[g_idx], lay->miss_offsets[g_idx + 1]};
                }
                const uint8_t* layer_base = model_.host_expert_arena() + static_cast<uint64_t>(l) * layer_bytes;
                cpu_pool_->start(layer_base, blob_bytes, w1_bytes, m.squared_relu_clamp, lay->latent_in, R, groups,
                                 miss_ng, lay->miss_tokens, lay->miss_weights, lay->miss_slots,
                                 m.num_experts_per_tok, lay->latent_cpu_slots, false);
                cpu_pool_->wait_only();
                doorbell_host_done_store(lay, win_seq);

                // Bookkeeping runs strictly OFF the GPU critical path (after doorbell_host_done_store unblocks GPU).
                record_doorbell_hits(l, lay);
                for (int g_idx = 0; g_idx < miss_ng; ++g_idx) {
                    record_doorbell_miss(l, groups[g_idx].expert_id);
                }
                model_.expert_cache().misses += static_cast<uint64_t>(miss_pairs);
                model_.expert_cache().hits += static_cast<uint64_t>(n_pairs - miss_pairs);
            } else {
                record_doorbell_hits(l, lay);
                model_.expert_cache().hits += static_cast<uint64_t>(n_pairs);
            }
        }
    }

    flush_pending_promos(std::max(0, m.n_moe - 1));
    return true;
}

void NemochonkSession::batch_take(const model::BatchView& v, int i) {
    const auto& m = model_.meta();
    const auto& seg = v.w.segs[static_cast<size_t>(i)];
    const auto& r = v.reqs[i];
    const int r0 = seg.row0;
    const int Ti = seg.rows;
    cudaStream_t cu = v.stream;

    if (cudaMemcpyAsync(d_logits_, d_batch_logits_ + static_cast<size_t>(r0) * m.vocab_size,
                        static_cast<size_t>(Ti) * m.vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, cu) != cudaSuccess) {
        moengine::log::error("moengine nemochonk", "batch_take: logits D2D copy failed");
    }
    if (r.logits != nullptr) {
        if (cudaMemcpyAsync(r.logits, d_batch_logits_ + static_cast<size_t>(r0 + Ti - 1) * m.vocab_size,
                            static_cast<size_t>(m.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, cu) != cudaSuccess) {
            moengine::log::error("moengine nemochonk", "batch_take: logits D2H copy failed");
        }
    }
    if (model_.mtp_enabled() && d_last_hidden_ && d_batch_last_hidden_ && Ti <= model_.spec_window() &&
        (steer_mod_.flags & core::kModifierBypassMtp) == 0u) {
        if (cudaMemcpyAsync(d_last_hidden_, d_batch_last_hidden_ + static_cast<size_t>(r0) * m.dim,
                            static_cast<size_t>(Ti) * m.dim * sizeof(float), cudaMemcpyDeviceToDevice, cu) != cudaSuccess) {
            moengine::log::error("moengine nemochonk", "batch_take: hidden D2D copy failed");
        }
        last_win_pos_ = r.pos;
        std::memcpy(last_win_tokens_, r.tokens, static_cast<size_t>(Ti) * sizeof(int32_t));
        mtp_pending_T_ = Ti;
    }
    last_T_ = Ti;
    last_window_pos_ = r.pos;
    cur_pos_ = r.pos + Ti;
    if (model_.dflash2_enabled()) {
        dflash2_pending_T_ = Ti;
        dflash2_pending_row0_ = r0;
        dflash2_pending_pos_ = r.pos;
    }
    const bool save_snaps = (Ti > 1 || r.row_tokens != nullptr) && Ti <= kMaxSpecWindow && gdp_rec_in_ != nullptr;
    last_save_snaps_ = save_snaps;
    last_batch_replay_ = save_snaps;
}

const int32_t* NemochonkSession::batch_draw(const model::BatchView& v, int i, std::string& err) {
    (void) err;
    const auto& m = model_.meta();
    const auto& seg = v.w.segs[static_cast<size_t>(i)];
    const auto& r = v.reqs[i];
    const int Ti = seg.rows;
    const int h = v.head[i];
    const int row_off = (h == 1 && Ti > 1) ? (Ti - 1) : 0;
    cudaStream_t cu = v.stream;

    moengine::kernels::SamplerParams sp;
    if (r.sampling) {
        sp = *r.sampling;
    } else {
        sp.greedy = true;
        sp.temperature = 0.0f;
    }
    if (!sp.logit_bias && has_bias_ && d_bias_) sp.logit_bias = d_bias_;
    last_sampling_ = sp;
    const bool sampled = !sp.greedy && sp.temperature > 0.0f;
    const bool narrow = moengine::kernels::sampler_list_len(sp.top_k, m.vocab_size) <=
                        moengine::kernels::kSamplerNarrowMax;
    if (model_.dflash2_enabled() && r.drawn_drafts && sampled && sp.draw_drafts && narrow && h == Ti && Ti > 1 &&
        d_df_draft_ids_ != nullptr) {
        sp.drafts = d_df_draft_ids_;
        sp.q_ids = d_df_q_ids_;
        sp.q_p = d_df_q_p_;
        sp.q_n = model_.dflash2().config().top_k;
        sp.n_drawn = Ti - 1;
    }
    const int* d_hist = nullptr;
    int hist_len = 0;
    if (r.history && r.history_len > 0 && sp.penalty_last_n > 0) {
        if (h < 0 || static_cast<size_t>(h) > static_cast<size_t>(INT32_MAX) / static_cast<size_t>(r.history_len)) {
            err = "nemochonk: batch sampler history size overflow";
            return nullptr;
        }
        const size_t need = static_cast<size_t>(h) * static_cast<size_t>(r.history_len);
        if (need > static_cast<size_t>(history_cap_)) {
            dev_free(d_history_);
            if (!dev_alloc(d_history_, need)) {
                err = "cudaMalloc failed for batch sampler history";
                return nullptr;
            }
            history_cap_ = static_cast<int>(need);
        }
        if (cudaMemcpyAsync(d_history_, r.history + static_cast<size_t>(row_off) * r.history_len,
                            need * sizeof(int32_t), cudaMemcpyHostToDevice, cu) != cudaSuccess) {
            err = "nemochonk: batch sampler history H2D copy failed";
            return nullptr;
        }
        d_hist = d_history_;
        hist_len = r.history_len;
    }
    moengine::kernels::sample_tokens(d_logits_ + static_cast<size_t>(row_off) * m.vocab_size, h, m.vocab_size, d_hist,
                                     hist_len, sp, d_pick_, cu);
    if (cudaMemcpyAsync(h_pick_, d_pick_, static_cast<size_t>(h) * sizeof(int32_t), cudaMemcpyDeviceToHost, cu) != cudaSuccess) {
        err = "nemochonk: batch_draw pick D2H copy failed";
        return nullptr;
    }
    return h_pick_;
}


model::Result NemochonkSession::decode_kept(ModelSession* const* sessions, const int* kept, int n) {
    const auto& m = model_.meta();
    int df_sb[kMaxBatchSegs], df_r0[kMaxBatchSegs], df_n[kMaxBatchSegs];
    int64_t df_p0[kMaxBatchSegs];
    int df_count = 0;
    cudaStream_t df_stream = nullptr;
    for (int i = 0; i < n; ++i) {
        auto* s = static_cast<NemochonkSession*>(sessions[i]);
        int k = kept[i];
        if (s->last_window_pos_ >= 0 && k >= 0 && k <= s->last_T_) {
            s->cur_pos_ = s->last_window_pos_ + k;
        }
        if (s->model_.mtp_enabled() && s->mtp_pending_T_ > 0) {
            s->settle_mtp_pending(k);
        }
        if (s->model_.dflash2_enabled() && s->dflash2_pending_T_ > 0) {
            const int dk = std::clamp(k, 0, s->dflash2_pending_T_);
            if (dk > 0 && df_count < kMaxBatchSegs) {
                if (df_stream == nullptr) df_stream = static_cast<cudaStream_t>(s->stream_);
                df_sb[df_count] = s->sess_idx_;
                df_r0[df_count] = s->dflash2_pending_row0_;
                df_n[df_count] = dk;
                df_p0[df_count] = s->dflash2_pending_pos_;
                ++df_count;
            }
            s->dflash2_pending_T_ = 0;
        }
        if (!s->last_save_snaps_) continue;
        const bool was_batch = s->last_batch_replay_;
        s->last_save_snaps_ = false;
        s->last_batch_replay_ = false;
        if (k <= 0 || k > s->last_T_ || s->last_T_ <= 0 || s->last_T_ > kMaxSpecWindow) continue;
        if (!s->gdp_rec_in_ || !s->gdp_rec_decay_ || !s->gdp_rec_beta_ || m.n_gdp <= 0) continue;
        cudaStream_t cu = static_cast<cudaStream_t>(s->stream_);
        const int T = s->last_T_;
        // The window's GDP state is committed/replayed on the session's own stream, so the next window's graph launch
        // (same stream) already orders behind it: no host sync here, and the whole replay runs as one graph launch.
        // Only take the shared gdp_ssm_win_ fast path when this session was the last writer of gdp_ssm_win_.
        const bool ssm_win_valid = !was_batch && s->gdp_ssm_win_ != nullptr && s->shared_owner_ != nullptr &&
                                   s->shared_owner_->gdp_ssm_win_owner_ == s;
        const bool full = ssm_win_valid && (k >= T);
        const int mode = full ? 1 : 0;
        const int key = full ? T : k;
        if (key <= 0 || key > kMaxSpecWindow) continue;
        void*& exec = s->gdp_replay_graphs_[mode][key];
        bool& failed = s->gdp_replay_failed_[mode][key];
        if (exec == nullptr && !failed) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(cu, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                s->record_gdp_replay_body(full, key);
                if (cudaStreamEndCapture(cu, &graph) == cudaSuccess && graph != nullptr) {
                    cudaGraphExec_t inst = nullptr;
                    if (cudaGraphInstantiate(&inst, graph, 0) == cudaSuccess) exec = inst;
                    cudaGraphDestroy(graph);
                }
            }
            if (exec == nullptr) {
                (void) cudaGetLastError();
                failed = true;
            }
        }
        if (exec != nullptr) {
            cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), cu);
        } else {
            s->record_gdp_replay_body(full, key);
        }
    }
    if (df_count > 0 && model_.dflash2_enabled()) {
        std::string derr;
        if (!model_.dflash2().commit_window(df_sb, df_r0, df_n, df_p0, df_count, df_stream, derr)) {
            return {model::Status::Error, "nemochonk: " + derr};
        }
    }
    return {};
}


}  // namespace moengine::models::nemochonk
