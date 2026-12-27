// src/models/nemochonk/session_spec.cpp - NemochonkSession MTP and DFlash2 speculative drafting.
#include "models/nemochonk/session_internal.hpp"

namespace moengine::models::nemochonk {

void NemochonkSession::mtp_populate_rows(const float* h_rows, const float* h_carry, const int32_t* tokens,
                                         int64_t pos0, int n_rows) {
    if (!model_.mtp_enabled() || !d_mtp_prompt_cat_ || !d_pre_norm_h_ || n_rows <= 0 || !h_rows || !tokens) return;
    // MTP KV cache follows global KV dtype (fp8_ds_mla 528 B/row by default, or BF16 1024 B/row with --kv bf16).
    if (!mtp_kv_data() || !mtp_idx_k_array_.data()) return;
    const auto& m = model_.meta();
    const auto& mtp = model_.mtp();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    const uint16_t* emb_host = model_.tok_embeddings_host();
    const int start = (h_carry == nullptr) ? 1 : 0;
    for (int base = start; base < n_rows; base += 32) {
        int st = std::min(32, n_rows - base);
        for (int i = 0; i < st; ++i) {
            int32_t tid = std::clamp(tokens[base + i], 0, m.vocab_size - 1);
            cudaMemcpyAsync(d_emb_bf16_ + static_cast<size_t>(i) * m.dim,
                            emb_host + static_cast<size_t>(tid) * m.dim,
                            static_cast<size_t>(m.dim) * sizeof(uint16_t), cudaMemcpyHostToDevice, cu);
        }
        moengine::kernels::to_f32(d_emb_bf16_, d_normed_, static_cast<int64_t>(st) * m.dim, stream_);
        const float* h_prev = nullptr;
        if (base == 0) {
            float* hp = d_shortcut_normed_;
            cudaMemcpyAsync(hp, h_carry, static_cast<size_t>(m.dim) * sizeof(float), cudaMemcpyDeviceToDevice, cu);
            if (st > 1) {
                cudaMemcpyAsync(hp + static_cast<size_t>(m.dim), h_rows,
                                static_cast<size_t>(st - 1) * m.dim * sizeof(float), cudaMemcpyDeviceToDevice, cu);
            }
            h_prev = hp;
        } else {
            h_prev = h_rows + static_cast<size_t>(base - 1) * m.dim;
        }
        moengine::kernels::rms_norm_rows(d_normed_, mtp.norm_e, d_mtp_prompt_cat_, static_cast<int64_t>(st), m.dim,
                                       m.norm_eps, stream_, 2 * m.dim);
        moengine::kernels::rms_norm_rows(h_prev, mtp.norm_h, d_mtp_prompt_cat_ + m.dim, static_cast<int64_t>(st), m.dim,
                                       m.norm_eps, stream_, 2 * m.dim);
        dense_linear(d_mtp_prompt_cat_, mtp.linear, d_mixer_out_, st);
        moengine::kernels::rms_norm_rows(d_mixer_out_, mtp.attn_norm, st, m.dim, m.norm_eps, d_ffn_out_, stream_);
        dense_linear3(d_ffn_out_, mtp.dsa.wk, d_dsa_k_, m.head_dim, mtp.dsa.wv, d_dsa_v_, m.head_dim, mtp.dsa.idx_wk,
                      d_idx_k_, m.dsa_head_dim, st);
        indexer_layernorm(d_idx_k_, mtp.dsa.idx_k_norm_w, mtp.dsa.idx_k_norm_b, st,
                          m.dsa_head_dim, m.dsa_norm_eps, d_idx_k_norm_, stream_);
        int pos = static_cast<int>(pos0 + base - 1);
        const auto mtp_kv_fmt = model_.mtp_kv_bf16() ? kernels::KvFmt::Bf16 : kernels::KvFmt::Fp8;
        const auto mtp_idx_fmt = model_.mtp_idx_bf16() ? kernels::IdxFmt::Bf16 : kernels::IdxFmt::Fp8;
        kernels::dsa_kv_append_only(d_dsa_k_, d_dsa_v_, mtp_kv_data(), mtp_kv_fmt, st, pos,
                                    m.head_dim, stream_, m.dsa_fp8_kv_scale_floor);
        kernels::dsa_indexer_append_only(d_idx_k_norm_, mtp_idx_k_array_.data(), st, pos, m.dsa_head_dim, stream_,
                                         mtp_idx_fmt, m.dsa_idx_k_amax_floor);
    }
}

void NemochonkSession::settle_mtp_pending(int kept_n) {
    if (!model_.mtp_enabled() || mtp_pending_T_ <= 0 || !d_last_hidden_ || last_window_pos_ < 0) {
        mtp_pending_T_ = 0;
        return;
    }
    const int k = std::clamp(kept_n, 0, mtp_pending_T_);
    mtp_pending_T_ = 0;
    if (k <= 0) return;
    const auto& m = model_.meta();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    mtp_populate_rows(d_last_hidden_, mtp_h_carry_valid_ ? d_mtp_h_carry_ : nullptr, last_win_tokens_,
                      last_window_pos_, k);
    cudaMemcpyAsync(d_mtp_h_carry_, d_last_hidden_ + static_cast<size_t>(k - 1) * m.dim,
                    static_cast<size_t>(m.dim) * sizeof(float), cudaMemcpyDeviceToDevice, cu);
    mtp_h_carry_valid_ = true;
    const int64_t next_slot = last_window_pos_ + k - 1;
    if (next_slot > mtp_dirty_from_) mtp_dirty_from_ = next_slot;
}

void NemochonkSession::settle_dflash2_pending(int kept_n) {
    if (!model_.dflash2_enabled() || dflash2_pending_T_ <= 0 || last_window_pos_ < 0) {
        dflash2_pending_T_ = 0;
        return;
    }
    const int k = std::clamp(kept_n, 0, dflash2_pending_T_);
    const int row0 = dflash2_pending_row0_;
    const int64_t pos = dflash2_pending_pos_;
    dflash2_pending_T_ = 0;
    if (k <= 0) return;
    std::string derr;
    if (!model_.dflash2().commit(0, sess_idx_, row0, k, pos, static_cast<cudaStream_t>(stream_), derr)) {
        moengine::log::warn("moengine nemochonk", "DFlash 2 pending commit failed: %s", derr.c_str());
    }
}

bool NemochonkSession::mtp_screen_head(const float* h_out, int32_t* out_id, float* out_lp) {
    const auto& m = model_.meta();
    const uint8_t* screen = model_.head_screen();
    if (screen == nullptr || d_mx_screen_scratch_ == nullptr || d_screen_q8_ == nullptr) {
        if (!screen_fallback_warned_) {
            screen_fallback_warned_ = true;
            moengine::log::warn("moengine nemochonk",
                                "MTP draft head screen unavailable (screen=%d scratch=%d q8=%d); using the full head",
                                screen != nullptr, d_mx_screen_scratch_ != nullptr, d_screen_q8_ != nullptr);
        }
        return false;
    }
    moengine::kernels::native_quantize_q8_1(h_out, d_screen_q8_, m.dim, 1, stream_);
    if (model_.output_weight().bf16) {
        moengine::kernels::mx_screen_top1_bf16(screen, model_.output_weight().bf16_weights(), d_screen_q8_, h_out,
                                               m.dim, m.vocab_size, nullptr, d_mx_screen_scratch_, out_id, nullptr,
                                               out_lp, stream_);
    } else {
        moengine::kernels::mx_screen_top1(screen, model_.output_weight().planes, d_screen_q8_, m.dim, m.vocab_size,
                                          nullptr, d_mx_screen_scratch_, out_id, nullptr, out_lp, stream_);
    }
    return true;
}

void NemochonkSession::record_mtp_chain_graphed(int steps, int max_keys) {
    const auto& m = model_.meta();
    const auto& mtp = model_.mtp();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    const moengine::kernels::PdlScope pdl(true, true);
    const size_t w1_bytes = static_cast<size_t>(m.expert_w1_bytes());
    const int max_groups = m.num_experts_per_tok;
    const int shared_h = m.expert_hidden_dim * m.num_shared_experts;
    const bool staged = use_staged_decode_experts(1);
    moengine::kernels::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;

    for (int j = 0; j < steps; ++j) {
        const int d = j + 1;
        const float* h_in = (j == 0) ? d_mtp_h_in_ : (((j - 1) % 2 == 0) ? d_mtp_h_a_ : d_mtp_h_b_);
        float* h_out = (j % 2 == 0) ? d_mtp_h_a_ : d_mtp_h_b_;
        const int32_t* d_step_pos = d_mtp_pos_ + j;

        kernels::emb_gather_bf16(model_.tok_embeddings_device(), d_draft_ids_ + j, d_emb_bf16_, m.dim, stream_);
        moengine::kernels::to_f32(d_emb_bf16_, d_mtp_x_, m.dim, stream_);
        moengine::kernels::rms_norm_rows(d_mtp_x_, mtp.norm_e, 1, m.dim, m.norm_eps, d_mtp_cat_, stream_);
        moengine::kernels::rms_norm_rows(h_in, mtp.norm_h, 1, m.dim, m.norm_eps, d_mtp_cat_ + m.dim, stream_);
        dense_linear(d_mtp_cat_, mtp.linear, d_mtp_res_, 1);

        moengine::kernels::rms_norm_rows(d_mtp_res_, mtp.moe.shortcut_norm, 1, m.dim, m.norm_eps, d_shortcut_normed_,
                                       stream_);
        dense_linear2(d_shortcut_normed_, mtp.moe.gate, d_router_logits_, m.num_experts, mtp.moe.down_proj,
                      d_latent_in_, m.expert_latent_dim, 1);
        kernels::sigmoid_bias_topk_router(d_router_logits_, mtp.moe.router_biases, d_router_ids_, d_router_w_, 1,
                                          m.num_experts, m.num_experts_per_tok, m.routed_scale, stream_);
        kernels::doorbell_plan_and_ring(d_router_ids_, d_router_w_, d_latent_in_, model_.expert_cache().d_expert_table_void(),
                                        m.n_moe, m.num_experts, 1, m.num_experts_per_tok, m.expert_latent_dim,
                                        d_win_id_, d_grp_blobs_, d_grp_offsets_, d_grp_tokens_, d_grp_slots_,
                                        d_grp_weights_, d_hit_ng_, d_doorbell_, stream_, m.n_moe + j);
        if (!staged) {
            moengine::kernels::native_quantize_mxfp8(d_latent_in_, d_x_q8_1_, m.expert_latent_dim, 1, stream_);
            cudaMemsetAsync(d_prefill_slots_, 0,
                            static_cast<size_t>(max_groups) * m.expert_latent_dim * sizeof(float), cu);
        } else {
            cudaMemsetAsync(d_experts_out_, 0,
                            static_cast<size_t>(max_groups) * m.expert_latent_dim * sizeof(float), cu);
        }

        // Drafter routed experts on the high-priority side stream beside the attention and shared expert.
        cudaStream_t side = static_cast<cudaStream_t>(side_stream_);
        cudaEvent_t fev = static_cast<cudaEvent_t>(side_fork_ev_);
        cudaEvent_t jev = static_cast<cudaEvent_t>(side_join_ev_);
        cudaEventRecord(fev, cu);
        cudaStreamWaitEvent(side, fev, 0);
        {
            const moengine::kernels::PdlScope side_pdl(true, true);
            if (staged) {
                launch_staged_decode_experts(d_router_ids_, d_latent_in_, 1, m.n_moe, side);
            } else {
                kernels::mxfp4_expert_w1_grouped_mxfp8(d_x_q8_1_, d_grp_blobs_, d_grp_offsets_, d_grp_tokens_,
                                                       d_h_q8_1_, max_groups, m.expert_latent_dim,
                                                       m.expert_hidden_dim, m.squared_relu_clamp, side, d_hit_ng_);
                kernels::mxfp4_expert_w2_grouped_mxfp8(d_h_q8_1_, d_grp_blobs_, d_grp_offsets_, d_grp_tokens_,
                                                       d_grp_weights_, d_latent_out_, max_groups, m.expert_latent_dim,
                                                       m.expert_hidden_dim, w1_bytes, side, d_hit_ng_, d_grp_slots_,
                                                       d_prefill_slots_);
            }
        }
        cudaEventRecord(jev, side);

        moengine::kernels::rms_norm_rows(d_mtp_res_, mtp.attn_norm, 1, m.dim, m.norm_eps, d_normed_, stream_);
        dense_linear3(d_normed_, mtp.dsa.wq, d_dsa_q_, m.n_heads * m.head_dim, mtp.dsa.wk, d_dsa_k_, m.head_dim,
                      mtp.dsa.wv, d_dsa_v_, m.head_dim, 1);
        dense_linear_packed(d_normed_, mtp.dsa.idx_wk, d_idx_k_, 1);
        indexer_layernorm(d_idx_k_, mtp.dsa.idx_k_norm_w, mtp.dsa.idx_k_norm_b, 1,
                          m.dsa_head_dim, m.dsa_norm_eps, d_idx_k_norm_, stream_);
        const auto mtp_kv_fmt = model_.mtp_kv_bf16() ? kernels::KvFmt::Bf16 : kernels::KvFmt::Fp8;
        const auto mtp_idx_fmt = model_.mtp_idx_bf16() ? kernels::IdxFmt::Bf16 : kernels::IdxFmt::Fp8;
        if (max_keys <= m.dsa_topk) {
            kernels::dsa_indexer_append_causal_dpos(d_idx_k_norm_, mtp_idx_k_array_.data(), d_topk_idx_, d_topk_cnt_,
                                                    1, d_step_pos, m.dsa_head_dim, m.dsa_topk, stream_, mtp_idx_fmt,
                                                    m.dsa_idx_k_amax_floor);
        } else {
            indexer_layernorm(d_normed_, mtp.dsa.idx_q_norm_w, mtp.dsa.idx_q_norm_b, 1, m.dim,
                              m.dsa_norm_eps, d_idx_q_in_, stream_);
            dense_linear(d_idx_q_in_, mtp.dsa.idx_wq, d_idx_q_, 1);
            bf16_tiny_linear(d_normed_, mtp.dsa.idx_w_proj, d_idx_w_, 1, m.dim, m.dsa_n_heads, stream_);
            kernels::dsa_indexer_append_and_topk_dpos(d_idx_q_, d_idx_k_norm_, d_idx_w_, mtp_idx_k_array_.data(),
                                                      d_idx_scores_, d_dsa_sel_, d_topk_idx_, d_topk_cnt_, 1,
                                                      d_step_pos, max_keys, static_cast<int>(max_ctx_), m.dsa_n_heads,
                                                      m.dsa_head_dim, m.dsa_topk, stream_, mtp_idx_fmt,
                                                      m.dsa_idx_q_amax_floor, m.dsa_idx_k_amax_floor);
        }
        kernels::dsa_sparse_mqa_dpos(d_dsa_q_, d_dsa_k_, d_dsa_v_, mtp_kv_data(), mtp_kv_fmt,
                                     d_topk_idx_, d_topk_cnt_, d_dsa_out_, d_dsa_mqa_scratch_, 1, d_step_pos,
                                     m.n_heads, m.head_dim, m.dsa_topk, stream_, m.dsa_fp8_kv_scale_floor);
        dense_linear(d_dsa_out_, mtp.dsa.wo, d_mixer_out_, 1);
        moengine::kernels::add_scaled(d_mtp_res_, d_mixer_out_, nullptr, m.dim, stream_);

        moengine::kernels::rms_norm_rows(d_mtp_res_, mtp.ffn_norm, 1, m.dim, m.norm_eps, d_normed_, stream_);
        dense_linear(d_normed_, mtp.moe.shared_w1, d_dense_h_, 1);
        kernels::clamped_relu2_inplace(d_dense_h_, shared_h, m.squared_relu_clamp, stream_);
        dense_linear(d_dense_h_, mtp.moe.shared_w2, d_shared_out_, 1);

        cudaStreamWaitEvent(cu, jev, 0);
        kernels::doorbell_wait_combine_slots_norm(d_doorbell_, m.n_moe + j,
                                                  staged ? d_experts_out_ : d_prefill_slots_, d_router_w_,
                                                  mtp.moe.routed_norm, 1, m.expert_latent_dim,
                                                  m.num_experts_per_tok, d_win_id_, m.norm_eps, d_latent_norm_,
                                                  stream_);
        dense_linear(d_latent_norm_, mtp.moe.up_proj, d_ffn_out_, 1);

        moengine::kernels::add_scaled(d_mtp_res_, d_ffn_out_, nullptr, m.dim, stream_);
        moengine::kernels::add_scaled(d_mtp_res_, d_shared_out_, nullptr, m.dim, stream_);
        moengine::kernels::rms_norm_rows(d_mtp_res_, mtp.norm, 1, m.dim, m.norm_eps, h_out, stream_);

        float* lp = d_draft_lp_ + static_cast<size_t>(j) * moengine::kernels::kLogprobStride;
        if (!mtp_screen_head(h_out, d_draft_ids_ + d, lp)) {
            dense_linear(h_out, model_.output_weight(), d_logits_, 1);
            moengine::kernels::sample_tokens(d_logits_, 1, m.vocab_size, nullptr, 0, sp, d_draft_ids_ + d, stream_);
            moengine::kernels::row_logprobs(d_logits_, 1, m.vocab_size, d_draft_ids_ + d, 0, lp, d_draft_lp_scr_,
                                          stream_);
        }
    }
}

void NemochonkSession::run_mtp_step(int d, const float* h_in, int64_t pos, float* h_out) {
    const auto& m = model_.meta();
    const auto& mtp = model_.mtp();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    cudaStream_t copy_cu = static_cast<cudaStream_t>(copy_stream_);
    cudaEvent_t copy_ev = static_cast<cudaEvent_t>(copy_event_);
    auto& promo = model_.expert_promo();
    if (promo.promo_pending) {
        cudaStreamWaitEvent(cu, copy_ev, 0);
        promo.promo_pending = false;
    }
    const bool staged = use_staged_decode_experts(1);

    kernels::emb_gather_bf16(model_.tok_embeddings_device(), d_draft_ids_ + d - 1, d_emb_bf16_, m.dim, stream_);
    moengine::kernels::to_f32(d_emb_bf16_, d_mtp_x_, m.dim, stream_);
    moengine::kernels::rms_norm_rows(d_mtp_x_, mtp.norm_e, 1, m.dim, m.norm_eps, d_mtp_cat_, stream_);
    moengine::kernels::rms_norm_rows(h_in, mtp.norm_h, 1, m.dim, m.norm_eps, d_mtp_cat_ + m.dim, stream_);
    dense_linear(d_mtp_cat_, mtp.linear, d_mtp_res_, 1);

    moengine::kernels::rms_norm_rows(d_mtp_res_, mtp.moe.shortcut_norm, 1, m.dim, m.norm_eps, d_shortcut_normed_,
                                   stream_);
    dense_linear2(d_shortcut_normed_, mtp.moe.gate, d_router_logits_, m.num_experts, mtp.moe.down_proj, d_latent_in_,
               m.expert_latent_dim, 1);
    kernels::sigmoid_bias_topk_router(d_router_logits_, mtp.moe.router_biases, d_router_ids_, d_router_w_, 1,
                                      m.num_experts, m.num_experts_per_tok, m.routed_scale, stream_);
    if (!staged) {
        moengine::kernels::native_quantize_mxfp8(d_latent_in_, d_x_q8_1_, m.expert_latent_dim, 1, stream_);
    }

    const int n_pairs = m.num_experts_per_tok;
    const uint64_t layer_bytes = model_.host_expert_layer_bytes();
    cudaMemcpyAsync(h_router_ids_, d_router_ids_, static_cast<size_t>(n_pairs) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, cu);
    cudaMemcpyAsync(h_router_w_, d_router_w_, static_cast<size_t>(n_pairs) * sizeof(float),
                    cudaMemcpyDeviceToHost, cu);
    cudaMemcpyAsync(h_latent_in_, d_latent_in_, static_cast<size_t>(m.expert_latent_dim) * sizeof(float),
                    cudaMemcpyDeviceToHost, cu);
    cudaStreamSynchronize(cu);

    int gpu_n = 0;
    CpuExpertGroup mtp_cpu_groups[32];
    int32_t mtp_cpu_toks[32];
    int32_t mtp_cpu_slots[32];
    float mtp_cpu_w[32];
    int cpu_n = 0;
    h_grp_offsets_[0] = 0;
    for (int p = 0; p < n_pairs; ++p) {
        const void* ptr = model_.mtp_expert_cache().fetch(m.n_moe, h_router_ids_[p], model_.host_expert_arena(),
                                                          layer_bytes, copy_stream_, true, 0x7fffffff, m.n_moe, true);
        if (ptr) {
            h_grp_blobs_[gpu_n] = ptr;
            h_grp_tokens_[gpu_n] = 0;
            h_grp_slots_[gpu_n] = p;
            h_grp_weights_[gpu_n] = h_router_w_[p];
            ++gpu_n;
            h_grp_offsets_[gpu_n] = gpu_n;
        } else {
            mtp_cpu_toks[cpu_n] = 0;
            mtp_cpu_slots[cpu_n] = p;
            mtp_cpu_w[cpu_n] = h_router_w_[p];
            mtp_cpu_groups[cpu_n] = {h_router_ids_[p], cpu_n, cpu_n + 1};
            ++cpu_n;
        }
    }
    if (gpu_n > 0) {
        cudaMemcpyAsync(d_grp_blobs_, h_grp_blobs_, static_cast<size_t>(gpu_n) * sizeof(void*), cudaMemcpyHostToDevice,
                        copy_cu);
        cudaMemcpyAsync(d_grp_offsets_, h_grp_offsets_, static_cast<size_t>(gpu_n + 1) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, copy_cu);
        cudaMemcpyAsync(d_grp_tokens_, h_grp_tokens_, static_cast<size_t>(gpu_n) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, copy_cu);
        cudaMemcpyAsync(d_grp_slots_, h_grp_slots_, static_cast<size_t>(gpu_n) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, copy_cu);
        cudaMemcpyAsync(d_grp_weights_, h_grp_weights_, static_cast<size_t>(gpu_n) * sizeof(float),
                        cudaMemcpyHostToDevice, copy_cu);
    }
    if (staged) model_.expert_cache().sync_device_table(copy_cu);
    cudaEventRecord(copy_ev, copy_cu);
    if (cpu_n > 0) {
        const uint8_t* layer_base = model_.host_expert_arena() + static_cast<uint64_t>(m.n_moe) * layer_bytes;
        cpu_pool_->start(layer_base, m.expert_blob_bytes(), static_cast<size_t>(m.expert_w1_bytes()),
                         m.squared_relu_clamp, h_latent_in_, 1, mtp_cpu_groups, cpu_n, mtp_cpu_toks, mtp_cpu_w,
                         mtp_cpu_slots, m.num_experts_per_tok, h_cpu_latent_, true);
    }

    cudaStream_t side = static_cast<cudaStream_t>(side_stream_);
    cudaEvent_t fev = static_cast<cudaEvent_t>(side_fork_ev_);
    cudaEvent_t jev = static_cast<cudaEvent_t>(side_join_ev_);
    cudaEventRecord(fev, cu);
    cudaStreamWaitEvent(side, fev, 0);
    if (staged) {
        cudaStreamWaitEvent(side, copy_ev, 0);
        cudaMemsetAsync(d_experts_out_, 0, static_cast<size_t>(n_pairs) * m.expert_latent_dim * sizeof(float), side);
        launch_staged_decode_experts(d_router_ids_, d_latent_in_, 1, m.n_moe, side);
    } else {
        cudaMemsetAsync(d_prefill_slots_, 0, static_cast<size_t>(n_pairs) * m.expert_latent_dim * sizeof(float),
                        side);
        cudaStreamWaitEvent(side, copy_ev, 0);
        if (gpu_n > 0) {
            kernels::mxfp4_expert_w1_grouped_mxfp8(d_x_q8_1_, d_grp_blobs_, d_grp_offsets_, d_grp_tokens_, d_h_q8_1_,
                                                   gpu_n, m.expert_latent_dim, m.expert_hidden_dim,
                                                   m.squared_relu_clamp, side);
            kernels::mxfp4_expert_w2_grouped_mxfp8(d_h_q8_1_, d_grp_blobs_, d_grp_offsets_, d_grp_tokens_,
                                                   d_grp_weights_, d_latent_out_, gpu_n, m.expert_latent_dim,
                                                   m.expert_hidden_dim, static_cast<size_t>(m.expert_w1_bytes()), side,
                                                   nullptr, d_grp_slots_, d_prefill_slots_);
        }
    }
    cudaEventRecord(jev, side);

    moengine::kernels::rms_norm_rows(d_mtp_res_, mtp.attn_norm, 1, m.dim, m.norm_eps, d_normed_, stream_);
    dense_linear3(d_normed_, mtp.dsa.wq, d_dsa_q_, m.n_heads * m.head_dim, mtp.dsa.wk, d_dsa_k_, m.head_dim, mtp.dsa.wv,
               d_dsa_v_, m.head_dim, 1);

    dense_linear_packed(d_normed_, mtp.dsa.idx_wk, d_idx_k_, 1);
    indexer_layernorm(d_normed_, mtp.dsa.idx_q_norm_w, mtp.dsa.idx_q_norm_b, 1, m.dim,
                      m.dsa_norm_eps, d_idx_q_in_, stream_);
    dense_linear(d_idx_q_in_, mtp.dsa.idx_wq, d_idx_q_, 1);
    indexer_layernorm(d_idx_k_, mtp.dsa.idx_k_norm_w, mtp.dsa.idx_k_norm_b, 1, m.dsa_head_dim,
                      m.dsa_norm_eps, d_idx_k_norm_, stream_);
    bf16_tiny_linear(d_normed_, mtp.dsa.idx_w_proj, d_idx_w_, 1, m.dim, m.dsa_n_heads, stream_);
    const auto mtp_kv_fmt = model_.mtp_kv_bf16() ? kernels::KvFmt::Bf16 : kernels::KvFmt::Fp8;
    const auto mtp_idx_fmt = model_.mtp_idx_bf16() ? kernels::IdxFmt::Bf16 : kernels::IdxFmt::Fp8;
    kernels::dsa_indexer_append_and_topk(d_idx_q_, d_idx_k_norm_, d_idx_w_, mtp_idx_k_array_.data(), d_idx_scores_,
                                         d_dsa_sel_, d_topk_idx_,
                                         d_topk_cnt_, 1, static_cast<int>(pos), static_cast<int>(max_ctx_),
                                         m.dsa_n_heads, m.dsa_head_dim, m.dsa_topk, stream_, mtp_idx_fmt,
                                         m.dsa_idx_q_amax_floor, m.dsa_idx_k_amax_floor);
    kernels::dsa_sparse_mqa(d_dsa_q_, d_dsa_k_, d_dsa_v_, mtp_kv_data(), mtp_kv_fmt,
                            d_topk_idx_, d_topk_cnt_, d_dsa_out_, d_dsa_mqa_scratch_, 1, static_cast<int>(pos),
                            static_cast<int>(max_ctx_), m.n_heads, m.head_dim, m.dsa_topk, stream_,
                            m.dsa_fp8_kv_scale_floor);
    dense_linear(d_dsa_out_, mtp.dsa.wo, d_mixer_out_, 1);
    moengine::kernels::add_scaled(d_mtp_res_, d_mixer_out_, nullptr, m.dim, stream_);

    moengine::kernels::rms_norm_rows(d_mtp_res_, mtp.ffn_norm, 1, m.dim, m.norm_eps, d_normed_, stream_);
    int shared_h = m.expert_hidden_dim * m.num_shared_experts;
    dense_linear(d_normed_, mtp.moe.shared_w1, d_dense_h_, 1);
    kernels::clamped_relu2_inplace(d_dense_h_, shared_h, m.squared_relu_clamp, stream_);
    dense_linear(d_dense_h_, mtp.moe.shared_w2, d_shared_out_, 1);

    if (cpu_n > 0) cpu_pool_->wait_only();
    cudaStreamWaitEvent(cu, jev, 0);
    if (cpu_n > 0) {
        std::memcpy(h_ring_slots_[0], mtp_cpu_slots, static_cast<size_t>(cpu_n) * sizeof(int32_t));
        cudaMemcpyAsync(d_latent_cpu_, h_cpu_latent_,
                        static_cast<size_t>(cpu_n) * m.expert_latent_dim * sizeof(float), cudaMemcpyHostToDevice, cu);
        cudaMemcpyAsync(d_ring_slots_[0], h_ring_slots_[0], static_cast<size_t>(cpu_n) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, cu);
        kernels::scatter_rows_to_slots(d_latent_cpu_, d_ring_slots_[0], staged ? d_experts_out_ : d_prefill_slots_,
                                       cpu_n, m.expert_latent_dim, stream_);
    }
    kernels::latent_combine_slots_norm(staged ? d_experts_out_ : d_prefill_slots_, d_router_w_, nullptr,
                                       mtp.moe.routed_norm, 1, m.expert_latent_dim, m.num_experts_per_tok, m.norm_eps,
                                       d_latent_norm_, stream_);
    dense_linear(d_latent_norm_, mtp.moe.up_proj, d_ffn_out_, 1);

    moengine::kernels::add_scaled(d_mtp_res_, d_ffn_out_, nullptr, m.dim, stream_);
    moengine::kernels::add_scaled(d_mtp_res_, d_shared_out_, nullptr, m.dim, stream_);
    moengine::kernels::rms_norm_rows(d_mtp_res_, mtp.norm, 1, m.dim, m.norm_eps, h_out, stream_);

    float* lp = d_draft_lp_ + static_cast<size_t>(d - 1) * moengine::kernels::kLogprobStride;
    if (!mtp_screen_head(h_out, d_draft_ids_ + d, lp)) {
        dense_linear(h_out, model_.output_weight(), d_logits_, 1);
        moengine::kernels::SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;
        moengine::kernels::sample_tokens(d_logits_, 1, m.vocab_size, nullptr, 0, sp, d_draft_ids_ + d, stream_);
        moengine::kernels::row_logprobs(d_logits_, 1, m.vocab_size, d_draft_ids_ + d, 0, lp, d_draft_lp_scr_, stream_);
    }
}


int NemochonkSession::max_draft() const {
    if (model_.dflash2_enabled()) return model_.dflash2().drafts();
    return kMaxMtpDrafts;
}

model::Result NemochonkSession::draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                                            const int* n, int count) {
    if (count <= 0) return {};
    if (count == 1) return peers[0]->draft_begin(anchors[0], pos[0], n[0]);
    if (!model_.dflash2_enabled()) {
        // Batched native MTP drafting: amortizes MTP linear/DSA/shared-expert weight reads and CPU doorbell
        // roundtrips across all concurrent active slots in one pass per draft step (Speculative-only, 0 KLD).
        const auto& m = model_.meta();
        const bool can_batch_mtp =
            model_.mtp_enabled() && count <= kMaxBatchSegs && count <= kMaxBatchRows && m.shortcut_moe &&
            m.head_dim == 256 && m.n_heads <= 16 && d_dsa_mqa_scratch_ != nullptr && d_mtp_prompt_cat_ != nullptr &&
            d_batch_last_hidden_ != nullptr && d_emb_f32_ != nullptr && d_streams_ != nullptr &&
            d_mtp_idx_k_ptrs_ != nullptr && d_mtp_kv_ptrs_ != nullptr && d_mtp_seg_pos_ != nullptr &&
            d_mtp_row0_ != nullptr && h_doorbell_ != nullptr && model_.expert_cache().d_expert_table() != nullptr &&
            (m.n_moe + kMaxMtpDrafts <= kernels::kDoorbellMaxLayers) &&
            (count * m.num_experts_per_tok <= kernels::kDoorbellMaxPairs);
        if (!can_batch_mtp) return ModelSession::draft_batch(peers, anchors, pos, n, count);

        std::vector<NemochonkSession*> ss(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            auto* s = dynamic_cast<NemochonkSession*>(peers[i]);
            if (s == nullptr || &s->model_ != &model_ || s->stream_ != stream_) {
                return ModelSession::draft_batch(peers, anchors, pos, n, count);
            }
            ss[static_cast<size_t>(i)] = s;
            s->draft_n_ = 0;
            s->dflash2_stored_ = false;
        }

        // 1. Settle any pending MTP KV rows per slot.
        for (int i = 0; i < count; ++i) {
            NemochonkSession* s = ss[static_cast<size_t>(i)];
            if (s->mtp_pending_T_ > 0 && s->last_window_pos_ >= 0) {
                s->settle_mtp_pending(static_cast<int>(pos[i] - s->last_window_pos_));
            }
        }

        // 2. Collect slots eligible for MTP drafting and prepare their initial hidden rows + KV capacity.
        struct ActiveSlot {
            NemochonkSession* s = nullptr;
            int32_t anchor = 0;
            int64_t pos = 0;
            int steps = 0;
            const float* cur_h = nullptr;
        };
        std::vector<ActiveSlot> act;
        act.reserve(static_cast<size_t>(count));
        int most = 0;
        cudaStream_t cu = static_cast<cudaStream_t>(stream_);
        const size_t kv_row = dsa_kv_row_bytes(m.head_dim, model_.mtp_kv_bf16());
        const size_t idx_row = dsa_idx_row_bytes(m.dsa_head_dim, model_.mtp_idx_bf16());

        for (int i = 0; i < count; ++i) {
            NemochonkSession* s = ss[static_cast<size_t>(i)];
            if (n[i] <= 0 || pos[i] < 1) continue;
            const float* cur_h = nullptr;
            if (s->last_win_pos_ >= 0) {
                int64_t h_row = pos[i] - 1 - s->last_win_pos_;
                if (h_row >= 0 && h_row < s->last_T_ && h_row < kMaxSpecWindow && s->d_last_hidden_) {
                    cur_h = s->d_last_hidden_ + static_cast<size_t>(h_row) * m.dim;
                }
            }
            if (!cur_h && s->mtp_h_carry_valid_ && pos[i] == s->cur_pos_ && s->d_mtp_h_carry_) {
                cur_h = s->d_mtp_h_carry_;
            }
            if (!cur_h) continue;
            const int steps = std::min({n[i], model_.spec_window() - 1, kMaxMtpDrafts});
            if (steps <= 0 || pos[i] - 1 + steps >= max_ctx_) continue;
            if (!s->ensure_kv_capacity(pos[i] + steps)) {
                return {model::Status::Error, "nemochonk: elastic KV grow failed"};
            }
            if (s->mtp_kv_data() && s->mtp_idx_k_array_.data()) {
                const int64_t old_valid = s->mtp_dirty_from_;
                const int64_t end_new = pos[i] - 1 + steps;
                if (old_valid > end_new) {
                    const RowRange kv_r =
                        elastic_kv_backed_row_range(end_new, old_valid, max_ctx_, s->mtp_kv_backed(), kv_row);
                    if (kv_r.count > 0) {
                        if (s->kv_on_host_) {
                            kernels::dsa_zero_bytes(s->mtp_kv_data() + static_cast<size_t>(kv_r.from) * kv_row,
                                                    static_cast<size_t>(kv_r.count) * kv_row, stream_);
                        } else {
                            cudaMemsetAsync(s->mtp_kv_data() + static_cast<size_t>(kv_r.from) * kv_row, 0,
                                            static_cast<size_t>(kv_r.count) * kv_row, cu);
                        }
                    }
                    const RowRange idx_r = elastic_kv_backed_row_range(end_new, old_valid, max_ctx_,
                                                                       s->mtp_idx_k_array_.backed(), idx_row);
                    if (idx_r.count > 0) {
                        cudaMemsetAsync(s->mtp_idx_k_array_.data() + static_cast<size_t>(idx_r.from) * idx_row, 0,
                                        static_cast<size_t>(idx_r.count) * idx_row, cu);
                    }
                }
                s->mtp_dirty_from_ = end_new;
            }
            const int32_t clamped_anchor = std::clamp(anchors[i], 0, m.vocab_size - 1);
            s->draft_ids_[0] = clamped_anchor;
            cudaMemcpyAsync(s->d_draft_ids_, s->draft_ids_, sizeof(int32_t), cudaMemcpyHostToDevice, cu);
            act.push_back({s, clamped_anchor, pos[i], steps, cur_h});
            most = std::max(most, steps);
        }
        if (act.empty()) return {};
        if (act.size() == 1) {
            return act[0].s->draft_begin(act[0].anchor, act[0].pos, act[0].steps);
        }

        // 3. Wait for any async expert promotion and sync device expert table once for the whole batch.
        auto& cache = model_.expert_cache();
        auto& promo = model_.expert_promo();
        if (promo.promo_pending) {
            cudaStreamWaitEvent(cu, static_cast<cudaEvent_t>(copy_event_), 0);
            promo.promo_pending = false;
        }
        cache.sync_device_table(stream_);

        const uint32_t win_seq = model_.next_doorbell_win_seq();
        *h_win_id_ = win_seq;
        cudaMemcpyAsync(d_win_id_, h_win_id_, sizeof(uint32_t), cudaMemcpyHostToDevice, cu);

        const auto& mtp = model_.mtp();
        const size_t w1_bytes = static_cast<size_t>(m.expert_w1_bytes());
        const int shared_h = m.expert_hidden_dim * m.num_shared_experts;
        const auto mtp_kv_fmt = model_.mtp_kv_bf16() ? kernels::KvFmt::Bf16 : kernels::KvFmt::Fp8;
        const auto mtp_idx_fmt = model_.mtp_idx_bf16() ? kernels::IdxFmt::Bf16 : kernels::IdxFmt::Fp8;
        const size_t idx_q_stride = static_cast<size_t>(m.dsa_n_heads) * m.dsa_head_dim;
        const size_t idx_w_stride = static_cast<size_t>(m.dsa_n_heads);
        float* const h_ping[2] = {d_batch_last_hidden_, d_emb_f32_};
        float* const res_buf = d_streams_;   // unused during draft_batch; >= kSubChunk * num_residuals * dim

        for (size_t k = 0; k < act.size(); ++k) {
            cudaMemcpyAsync(h_ping[0] + k * static_cast<size_t>(m.dim), act[k].cur_h,
                            static_cast<size_t>(m.dim) * sizeof(float), cudaMemcpyDeviceToDevice, cu);
        }

        // Pre-populate disjoint per-step DSA pointer/position tables in batch_ptr_tables_host_ and upload ONCE.
        int step_R[kMaxMtpDrafts] = {};
        int step_slot_idx[kMaxMtpDrafts][kMaxBatchSegs] = {};
        for (int j = 0; j < most; ++j) {
            const size_t base = static_cast<size_t>(j) * kMaxBatchSegs;
            const size_t rbase = static_cast<size_t>(j) * (kMaxBatchSegs + 1);
            int r = 0;
            for (size_t k = 0; k < act.size(); ++k) {
                if (j >= act[k].steps) continue;
                step_slot_idx[j][r] = static_cast<int>(k);
                h_mtp_idx_k_ptrs_[base + static_cast<size_t>(r)] = act[k].s->mtp_idx_k_array_.data();
                h_mtp_kv_ptrs_[base + static_cast<size_t>(r)] = act[k].s->mtp_kv_data();
                h_mtp_seg_pos_[base + static_cast<size_t>(r)] = static_cast<int32_t>(act[k].pos - 1 + j);
                h_mtp_row0_[rbase + static_cast<size_t>(r)] = r;
                ++r;
            }
            h_mtp_row0_[rbase + static_cast<size_t>(r)] = r;
            step_R[j] = r;
        }
        cudaMemcpyAsync(batch_ptr_tables_dev_, batch_ptr_tables_host_, batch_ptr_tables_bytes_,
                        cudaMemcpyHostToDevice, cu);

        moengine::kernels::SamplerParams sp;
        sp.greedy = true;
        sp.temperature = 0.0f;

        // 4. Enqueue all `most` batched MTP steps onto GPU (overlapping routed experts on side_stream_).
        {
            const moengine::kernels::PdlScope pdl(true, true);
            for (int j = 0; j < most; ++j) {
                const int R = step_R[j];
                if (R <= 0) continue;
                const int d = j + 1;
                const size_t base = static_cast<size_t>(j) * kMaxBatchSegs;
                const size_t rbase = static_cast<size_t>(j) * (kMaxBatchSegs + 1);
                float* h_in_all = h_ping[j & 1];
                float* h_out_all = h_ping[(j + 1) & 1];
                const int max_groups = R * m.num_experts_per_tok;
                const bool staged = use_staged_decode_experts(R);

                // Gather embeddings & compact hidden states for the R slots active at step j.
                for (int r = 0; r < R; ++r) {
                    const int k = step_slot_idx[j][r];
                    NemochonkSession* s = act[static_cast<size_t>(k)].s;
                    kernels::emb_gather_bf16(model_.tok_embeddings_device(), s->d_draft_ids_ + j,
                                             d_emb_bf16_ + static_cast<size_t>(r) * m.dim, m.dim, stream_);
                    if (r != k) {
                        cudaMemcpyAsync(d_shortcut_normed_ + static_cast<size_t>(r) * m.dim,
                                        h_in_all + static_cast<size_t>(k) * m.dim,
                                        static_cast<size_t>(m.dim) * sizeof(float), cudaMemcpyDeviceToDevice, cu);
                    }
                }
                const bool compacted_h = (R < static_cast<int>(act.size()));
                if (compacted_h) {
                    for (int r = 0; r < R; ++r) {
                        const int k = step_slot_idx[j][r];
                        if (r == k) {
                            cudaMemcpyAsync(d_shortcut_normed_ + static_cast<size_t>(r) * m.dim,
                                            h_in_all + static_cast<size_t>(k) * m.dim,
                                            static_cast<size_t>(m.dim) * sizeof(float), cudaMemcpyDeviceToDevice, cu);
                        }
                    }
                }
                const float* h_in_packed = compacted_h ? d_shortcut_normed_ : h_in_all;

                moengine::kernels::to_f32(d_emb_bf16_, d_normed_, static_cast<int64_t>(R) * m.dim, stream_);
                moengine::kernels::rms_norm_rows(d_normed_, mtp.norm_e, d_mtp_prompt_cat_, static_cast<int64_t>(R),
                                                 m.dim, m.norm_eps, stream_, 2 * m.dim);
                moengine::kernels::rms_norm_rows(h_in_packed, mtp.norm_h, d_mtp_prompt_cat_ + m.dim,
                                                 static_cast<int64_t>(R), m.dim, m.norm_eps, stream_, 2 * m.dim);
                dense_linear(d_mtp_prompt_cat_, mtp.linear, res_buf, R);

                // Shortcut routed experts (ring doorbell + fork GPU hits onto side_stream_).
                moengine::kernels::rms_norm_rows(res_buf, mtp.moe.shortcut_norm, R, m.dim, m.norm_eps,
                                                 d_shortcut_normed_, stream_);
                dense_linear2(d_shortcut_normed_, mtp.moe.gate, d_router_logits_, m.num_experts, mtp.moe.down_proj,
                              d_latent_in_, m.expert_latent_dim, R);
                kernels::sigmoid_bias_topk_router(d_router_logits_, mtp.moe.router_biases, d_router_ids_, d_router_w_,
                                                  R, m.num_experts, m.num_experts_per_tok, m.routed_scale, stream_);
                kernels::doorbell_plan_and_ring(d_router_ids_, d_router_w_, d_latent_in_,
                                                cache.d_expert_table_void(), m.n_moe, m.num_experts, R,
                                                m.num_experts_per_tok, m.expert_latent_dim, d_win_id_, d_grp_blobs_,
                                                d_grp_offsets_, d_grp_tokens_, d_grp_slots_, d_grp_weights_, d_hit_ng_,
                                                d_doorbell_, stream_, m.n_moe + j);
                if (!staged) {
                    moengine::kernels::native_quantize_mxfp8(d_latent_in_, d_x_q8_1_, m.expert_latent_dim, R, stream_);
                    cudaMemsetAsync(d_prefill_slots_, 0,
                                    static_cast<size_t>(max_groups) * m.expert_latent_dim * sizeof(float), cu);
                } else {
                    cudaMemsetAsync(d_experts_out_, 0,
                                    static_cast<size_t>(max_groups) * m.expert_latent_dim * sizeof(float), cu);
                }

                cudaStream_t side = static_cast<cudaStream_t>(side_stream_);
                cudaEvent_t fev = static_cast<cudaEvent_t>(side_fork_ev_);
                cudaEvent_t jev = static_cast<cudaEvent_t>(side_join_ev_);
                cudaEventRecord(fev, cu);
                cudaStreamWaitEvent(side, fev, 0);
                {
                    const moengine::kernels::PdlScope side_pdl(true, true);
                    if (staged) {
                        launch_staged_decode_experts(d_router_ids_, d_latent_in_, R, m.n_moe, side);
                    } else {
                        kernels::mxfp4_expert_w1_grouped_mxfp8(d_x_q8_1_, d_grp_blobs_, d_grp_offsets_, d_grp_tokens_,
                                                               d_h_q8_1_, max_groups, m.expert_latent_dim,
                                                               m.expert_hidden_dim, m.squared_relu_clamp, side,
                                                               d_hit_ng_);
                        kernels::mxfp4_expert_w2_grouped_mxfp8(d_h_q8_1_, d_grp_blobs_, d_grp_offsets_, d_grp_tokens_,
                                                               d_grp_weights_, d_latent_out_, max_groups,
                                                               m.expert_latent_dim, m.expert_hidden_dim, w1_bytes, side,
                                                               d_hit_ng_, d_grp_slots_, d_prefill_slots_);
                    }
                }
                cudaEventRecord(jev, side);

                // Batched MTP DSA across all R slots simultaneously.
                moengine::kernels::rms_norm_rows(res_buf, mtp.attn_norm, R, m.dim, m.norm_eps, d_normed_, stream_);
                dense_linear3(d_normed_, mtp.dsa.wq, d_dsa_q_, m.n_heads * m.head_dim, mtp.dsa.wk, d_dsa_k_, m.head_dim,
                              mtp.dsa.wv, d_dsa_v_, m.head_dim, R);
                dense_linear_packed(d_normed_, mtp.dsa.idx_wk, d_idx_k_, R);
                indexer_layernorm(d_idx_k_, mtp.dsa.idx_k_norm_w, mtp.dsa.idx_k_norm_b, R, m.dsa_head_dim,
                                  m.dsa_norm_eps, d_idx_k_norm_, stream_);
                kernels::DsaSegTable idx_segs{
                    .n = R,
                    .row0 = d_mtp_row0_ + rbase,
                    .pos = d_mtp_seg_pos_ + base,
                    .caches = d_mtp_idx_k_ptrs_ + base,
                };
                kernels::dsa_indexer_append_causal_segs(d_idx_k_norm_, idx_segs, R, d_topk_idx_, d_topk_cnt_,
                                                        m.dsa_head_dim, m.dsa_topk, stream_, mtp_idx_fmt,
                                                        m.dsa_idx_k_amax_floor);
                bool any_topk = false;
                for (int r = 0; r < R; ++r) {
                    if (h_mtp_seg_pos_[base + static_cast<size_t>(r)] + 1 > m.dsa_topk) {
                        any_topk = true;
                        break;
                    }
                }
                if (any_topk) {
                    indexer_layernorm(d_normed_, mtp.dsa.idx_q_norm_w, mtp.dsa.idx_q_norm_b, R, m.dim, m.dsa_norm_eps,
                                      d_idx_q_in_, stream_);
                    dense_linear(d_idx_q_in_, mtp.dsa.idx_wq, d_idx_q_, R);
                    bf16_tiny_linear(d_normed_, mtp.dsa.idx_w_proj, d_idx_w_, R, m.dim, m.dsa_n_heads, stream_);
                    for (int r = 0; r < R; ++r) {
                        const int max_k = h_mtp_seg_pos_[base + static_cast<size_t>(r)] + 1;
                        if (max_k <= m.dsa_topk) continue;
                        kernels::dsa_indexer_topk_only_dpos_ptrs(
                            d_idx_q_ + static_cast<size_t>(r) * idx_q_stride,
                            d_idx_w_ + static_cast<size_t>(r) * idx_w_stride,
                            d_mtp_idx_k_ptrs_ + base + static_cast<size_t>(r), d_idx_scores_, d_dsa_sel_,
                            d_topk_idx_ + static_cast<size_t>(r) * m.dsa_topk, 1,
                            d_mtp_seg_pos_ + base + static_cast<size_t>(r), max_k, static_cast<int>(max_ctx_),
                            m.dsa_n_heads, m.dsa_head_dim, m.dsa_topk, stream_, mtp_idx_fmt, m.dsa_idx_q_amax_floor);
                    }
                }
                kernels::DsaSegTable kv_segs{
                    .n = R,
                    .row0 = d_mtp_row0_ + rbase,
                    .pos = d_mtp_seg_pos_ + base,
                    .caches = d_mtp_kv_ptrs_ + base,
                };
                kernels::dsa_sparse_mqa_segs(d_dsa_q_, d_dsa_k_, d_dsa_v_, kv_segs, R, mtp_kv_fmt, d_topk_idx_,
                                             d_topk_cnt_, d_dsa_out_, d_dsa_mqa_scratch_, m.n_heads, m.head_dim,
                                             m.dsa_topk, stream_, m.dsa_fp8_kv_scale_floor);
                dense_linear(d_dsa_out_, mtp.dsa.wo, d_mixer_out_, R);
                moengine::kernels::add_scaled(res_buf, d_mixer_out_, nullptr, static_cast<int64_t>(R) * m.dim, stream_);

                // Batched shared expert + join routed experts.
                moengine::kernels::rms_norm_rows(res_buf, mtp.ffn_norm, R, m.dim, m.norm_eps, d_normed_, stream_);
                dense_linear(d_normed_, mtp.moe.shared_w1, d_dense_h_, R);
                kernels::clamped_relu2_inplace(d_dense_h_, static_cast<int64_t>(R) * shared_h, m.squared_relu_clamp,
                                               stream_);
                dense_linear(d_dense_h_, mtp.moe.shared_w2, d_shared_out_, R);

                cudaStreamWaitEvent(cu, jev, 0);
                kernels::doorbell_wait_combine_slots_norm(d_doorbell_, m.n_moe + j,
                                                          staged ? d_experts_out_ : d_prefill_slots_, d_router_w_,
                                                          mtp.moe.routed_norm, R, m.expert_latent_dim,
                                                          m.num_experts_per_tok, d_win_id_, m.norm_eps, d_latent_norm_,
                                                          stream_);
                dense_linear(d_latent_norm_, mtp.moe.up_proj, d_ffn_out_, R);
                moengine::kernels::add_scaled(res_buf, d_ffn_out_, nullptr, static_cast<int64_t>(R) * m.dim, stream_);
                moengine::kernels::add_scaled(res_buf, d_shared_out_, nullptr, static_cast<int64_t>(R) * m.dim,
                                              stream_);
                moengine::kernels::rms_norm_rows(res_buf, mtp.norm, R, m.dim, m.norm_eps, d_normed_, stream_);

                // Scatter normalized hidden state back to each active slot's index in h_out_all, then sample next draft.
                const bool use_screen = (model_.head_screen() != nullptr && d_mx_screen_scratch_ != nullptr &&
                                         d_screen_q8_ != nullptr);
                if (!use_screen) {
                    dense_linear(d_normed_, model_.output_weight(), d_batch_logits_, R);
                }
                for (int r = 0; r < R; ++r) {
                    const int k = step_slot_idx[j][r];
                    NemochonkSession* s = act[static_cast<size_t>(k)].s;
                    const float* h_row = d_normed_ + static_cast<size_t>(r) * m.dim;
                    cudaMemcpyAsync(h_out_all + static_cast<size_t>(k) * m.dim, h_row,
                                    static_cast<size_t>(m.dim) * sizeof(float), cudaMemcpyDeviceToDevice, cu);
                    float* lp = s->d_draft_lp_ + static_cast<size_t>(j) * moengine::kernels::kLogprobStride;
                    if (!use_screen || !mtp_screen_head(h_row, s->d_draft_ids_ + d, lp)) {
                        const float* lrow = d_batch_logits_ + static_cast<size_t>(r) * m.vocab_size;
                        moengine::kernels::sample_tokens(lrow, 1, m.vocab_size, nullptr, 0, sp, s->d_draft_ids_ + d,
                                                         stream_);
                        moengine::kernels::row_logprobs(lrow, 1, m.vocab_size, s->d_draft_ids_ + d, 0, lp,
                                                        d_draft_lp_scr_, stream_);
                    }
                }
            }
        }

        // 5. Service the `most` MTP doorbells on the host CPU pool while GPU streams through all draft steps.
        const uint64_t layer_bytes = model_.host_expert_layer_bytes();
        const uint64_t blob_bytes = m.expert_blob_bytes();
        const uint8_t* layer_base = model_.host_expert_arena() + static_cast<uint64_t>(m.n_moe) * layer_bytes;
        if (cache.all_resident()) {
            for (int j = 0; j < most; ++j) {
                cache.hits += static_cast<uint64_t>(step_R[j]) * static_cast<uint64_t>(m.num_experts_per_tok);
            }
        } else {
            for (int j = 0; j < most; ++j) {
                const int R = step_R[j];
                if (R <= 0) continue;
                const int n_pairs = R * m.num_experts_per_tok;
                auto* lay = &h_doorbell_->layers[m.n_moe + j];
                uint32_t seq_val = 0;
                std::string derr;
                if (!doorbell_host_wait_seq(h_doorbell_, lay, win_seq, cu, "mtp_batch", j, seq_val, derr)) {
                    return {model::Status::Error, derr};
                }
                record_doorbell_hits(m.n_moe, lay);
                const int miss_ng = static_cast<int>(seq_val & 0xffu);
                if (miss_ng > 0) {
                    CpuExpertGroup groups[kernels::kDoorbellMaxPairs];
                    const int miss_pairs = lay->miss_offsets[miss_ng];
                    for (int g = 0; g < miss_ng; ++g) {
                        const int eid = lay->miss_eids[g];
                        groups[g] = {eid, lay->miss_offsets[g], lay->miss_offsets[g + 1]};
                        record_doorbell_miss(m.n_moe, eid);
                    }
                    cache.misses += static_cast<uint64_t>(miss_pairs);
                    cache.hits += static_cast<uint64_t>(n_pairs - miss_pairs);
                    cpu_pool_->start(layer_base, blob_bytes, w1_bytes, m.squared_relu_clamp, lay->latent_in, R, groups,
                                     miss_ng, lay->miss_tokens, lay->miss_weights, lay->miss_slots,
                                     m.num_experts_per_tok, lay->latent_cpu_slots, false);
                    cpu_pool_->wait_only();
                    doorbell_host_done_store(lay, win_seq);
                } else {
                    cache.hits += static_cast<uint64_t>(n_pairs);
                }
            }
        }

        // 6. Async D2H copy of drafted IDs + logprobs for every active slot (draft_end syncs stream_).
        for (const ActiveSlot& a : act) {
            cudaMemcpyAsync(a.s->draft_ids_, a.s->d_draft_ids_ + 1,
                            static_cast<size_t>(a.steps) * sizeof(int32_t), cudaMemcpyDeviceToHost, cu);
            cudaMemcpyAsync(a.s->h_draft_lp_, a.s->d_draft_lp_,
                            static_cast<size_t>(a.steps) * moengine::kernels::kLogprobStride * sizeof(float),
                            cudaMemcpyDeviceToHost, cu);
            a.s->draft_n_ = a.steps;
        }
        return {};
    }
    for (int i = 0; i < count; ++i) {
        auto* s = dynamic_cast<NemochonkSession*>(peers[i]);
        if (s == nullptr || &s->model_ != &model_) {
            return {model::Status::Error, "nemochonk: a draft batch of sessions of another model"};
        }
        s->draft_n_ = 0;
        s->dflash2_stored_ = false;
        model::Result r = s->draft_begin(anchors[i], pos[i], n[i]);
        if (!r.ok()) return r;
        if (s->draft_n_ > 0) {
            const int max_n = std::min(s->draft_n_, s->max_draft());
            const int got = model_.dflash2().take(static_cast<cudaStream_t>(s->stream_), s->draft_ids_, s->draft_conf_,
                                                  max_n);
            s->draft_n_ = std::clamp(got, 0, max_n);
            s->dflash2_stored_ = true;
            if (s->d_df_draft_ids_ != nullptr && s->draft_n_ > 0) {
                cudaMemcpyAsync(s->d_df_draft_ids_, s->draft_ids_,
                                static_cast<size_t>(s->draft_n_) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                static_cast<cudaStream_t>(s->stream_));
            }
        }
    }
    return {};
}

model::Result NemochonkSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    draft_n_ = 0;
    dflash2_stored_ = false;
    if (model_.dflash2_enabled()) {
        if (n <= 0 || pos < 1 || pos >= max_ctx_) return {};
        if (mtp_pending_T_ > 0 && last_window_pos_ >= 0) {
            settle_mtp_pending(static_cast<int>(pos - last_window_pos_));
        }
        if (dflash2_pending_T_ > 0 && last_window_pos_ >= 0) {
            settle_dflash2_pending(static_cast<int>(pos - last_window_pos_));
        }
        moengine::kernels::CandidateDraw draw;
        const bool sampled = !last_sampling_.greedy && last_sampling_.temperature > 0.0f;
        const bool narrow = moengine::kernels::sampler_list_len(last_sampling_.top_k, model_.meta().vocab_size) <=
                            moengine::kernels::kSamplerNarrowMax;
        draw.temperature = (sampled && narrow && last_sampling_.draw_drafts) ? last_sampling_.temperature : 0.0f;
        draw.seed = last_sampling_.seed;
        draw.pos0 = pos + 1;
        draw.q_ids = d_df_q_ids_;
        draw.q_p = d_df_q_p_;
        std::string derr;
        if (!model_.dflash2().draft(sess_idx_, anchor, pos, static_cast<cudaStream_t>(stream_), derr, draw)) {
            return {model::Status::Error, "nemochonk: " + derr};
        }
        draft_n_ = std::min(model_.dflash2().drafts(), max_draft());
        return {};
    }
    if (!model_.mtp_enabled() || n <= 0 || pos < 1) return {};
    if (mtp_pending_T_ > 0 && last_window_pos_ >= 0) {
        settle_mtp_pending(static_cast<int>(pos - last_window_pos_));
    }
    const auto& m = model_.meta();
    const float* cur_h = nullptr;
    if (last_win_pos_ >= 0) {
        int64_t h_row = pos - 1 - last_win_pos_;
        if (h_row >= 0 && h_row < last_T_ && h_row < kMaxSpecWindow && d_last_hidden_) {
            cur_h = d_last_hidden_ + static_cast<size_t>(h_row) * m.dim;
        }
    }
    if (!cur_h && mtp_h_carry_valid_ && pos == cur_pos_ && d_mtp_h_carry_) {
        cur_h = d_mtp_h_carry_;
    }
    if (!cur_h) return {};

    int steps = std::min({n, model_.spec_window() - 1, kMaxMtpDrafts});
    if (steps <= 0 || pos - 1 + steps >= max_ctx_) return {};
    if (!ensure_kv_capacity(pos + steps)) {
        return {model::Status::Error, "nemochonk: elastic KV grow failed"};
    }

    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    if (mtp_kv_data() && mtp_idx_k_array_.data()) {
        const int64_t old_valid = mtp_dirty_from_;
        const int64_t end_new = pos - 1 + steps;
        const size_t kv_row = dsa_kv_row_bytes(m.head_dim, model_.mtp_kv_bf16());
        const size_t idx_row = dsa_idx_row_bytes(m.dsa_head_dim, model_.mtp_idx_bf16());
        const auto zero_rows = [&](int64_t from, int64_t to) {
            const RowRange kv_r = elastic_kv_backed_row_range(from, to, max_ctx_, mtp_kv_backed(), kv_row);
            if (kv_r.count > 0) {
                if (kv_on_host_) {
                    kernels::dsa_zero_bytes(mtp_kv_data() + static_cast<size_t>(kv_r.from) * kv_row,
                                            static_cast<size_t>(kv_r.count) * kv_row, stream_);
                } else {
                    cudaMemsetAsync(mtp_kv_data() + static_cast<size_t>(kv_r.from) * kv_row, 0,
                                    static_cast<size_t>(kv_r.count) * kv_row, cu);
                }
            }
            const RowRange idx_r = elastic_kv_backed_row_range(from, to, max_ctx_, mtp_idx_k_array_.backed(), idx_row);
            if (idx_r.count > 0) {
                cudaMemsetAsync(mtp_idx_k_array_.data() + static_cast<size_t>(idx_r.from) * idx_row, 0,
                                static_cast<size_t>(idx_r.count) * idx_row, cu);
            }
        };
        if (old_valid > end_new) zero_rows(end_new, old_valid);     // stale speculative rows after a rejected draft
        mtp_dirty_from_ = end_new;
    }

    draft_ids_[0] = std::clamp(anchor, 0, m.vocab_size - 1);
    cudaMemcpyAsync(d_draft_ids_, draft_ids_, sizeof(int32_t), cudaMemcpyHostToDevice, cu);

    const int bucket = decode_ctx_bucket(pos - 1 + steps, m.dsa_topk);
    const int max_keys = decode_ctx_bucket_max_keys(bucket, m.dsa_topk, max_ctx_);
    const bool can_graph = model_.expert_cache().is_full() && model_.expert_cache().d_expert_table() != nullptr &&
                           h_doorbell_ != nullptr && m.shortcut_moe &&
                           (m.n_moe + steps <= kernels::kDoorbellMaxLayers) &&
                           m.num_experts_per_tok <= kernels::kDoorbellMaxPairs && !mtp_graph_failed_[steps][bucket];

    if (can_graph) {
        auto& cache = model_.expert_cache();
        auto& promo = model_.expert_promo();
        if (promo.promo_pending) {
            cudaStreamWaitEvent(cu, static_cast<cudaEvent_t>(copy_event_), 0);
            promo.promo_pending = false;
        }
        cache.sync_device_table(stream_);
        const uint32_t win_seq = model_.next_doorbell_win_seq();
        *h_win_id_ = win_seq;
        for (int j = 0; j < steps; ++j) h_mtp_pos_[j] = static_cast<int32_t>(pos - 1 + j);
        cudaMemcpyAsync(d_win_id_, h_win_id_, sizeof(uint32_t), cudaMemcpyHostToDevice, cu);
        cudaMemcpyAsync(d_mtp_pos_, h_mtp_pos_, static_cast<size_t>(steps) * sizeof(int32_t), cudaMemcpyHostToDevice,
                        cu);
        cudaMemcpyAsync(d_mtp_h_in_, cur_h, static_cast<size_t>(m.dim) * sizeof(float), cudaMemcpyDeviceToDevice, cu);

        if (!mtp_graphs_[steps][bucket]) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(cu, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                record_mtp_chain_graphed(steps, max_keys);
                if (cudaStreamEndCapture(cu, &graph) == cudaSuccess && graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    if (cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess) {
                        mtp_graphs_[steps][bucket] = exec;
                    }
                    cudaGraphDestroy(graph);
                }
            }
            if (!mtp_graphs_[steps][bucket]) {
                if (!mtp_graph_failed_[steps][bucket]) {
                    moengine::log::warn("moengine nemochonk",
                                        "MTP CUDA graph capture failed (steps=%d, bucket=%d); drafting runs eagerly",
                                        steps, bucket);
                }
                mtp_graph_failed_[steps][bucket] = true;
            }
        }

        if (mtp_graphs_[steps][bucket]) {
            const cudaError_t le = cudaGraphLaunch(static_cast<cudaGraphExec_t>(mtp_graphs_[steps][bucket]), cu);
            if (le != cudaSuccess) {
                return {model::Status::Error,
                        std::string("nemochonk: MTP CUDA graph launch failed: ") + cudaGetErrorString(le)};
            }

            const uint64_t layer_bytes = model_.host_expert_layer_bytes();
            const uint64_t blob_bytes = m.expert_blob_bytes();
            const size_t w1_bytes = static_cast<size_t>(m.expert_w1_bytes());
            const int n_pairs = m.num_experts_per_tok;
            const uint8_t* layer_base = model_.host_expert_arena() + static_cast<uint64_t>(m.n_moe) * layer_bytes;

            if (model_.expert_cache().all_resident()) {
                model_.expert_cache().hits += static_cast<uint64_t>(n_pairs) * static_cast<uint64_t>(steps);
            } else {
            for (int j = 0; j < steps; ++j) {
                auto* lay = &h_doorbell_->layers[m.n_moe + j];
                uint32_t seq_val = 0;
                std::string derr;
                if (!doorbell_host_wait_seq(h_doorbell_, lay, win_seq, cu, "mtp", j, seq_val, derr)) {
                    return {model::Status::Error, derr};
                }
                record_doorbell_hits(m.n_moe, lay);
                int miss_ng = static_cast<int>(seq_val & 0xffu);
                if (miss_ng > 0) {
                    CpuExpertGroup groups[kernels::kDoorbellMaxPairs];
                    int miss_pairs = lay->miss_offsets[miss_ng];
                    for (int g = 0; g < miss_ng; ++g) {
                        int eid = lay->miss_eids[g];
                        groups[g] = {eid, lay->miss_offsets[g], lay->miss_offsets[g + 1]};
                        record_doorbell_miss(m.n_moe, eid);
                    }
                    model_.expert_cache().misses += static_cast<uint64_t>(miss_pairs);
                    model_.expert_cache().hits += static_cast<uint64_t>(n_pairs - miss_pairs);
                    cpu_pool_->start(layer_base, blob_bytes, w1_bytes, m.squared_relu_clamp, lay->latent_in, 1, groups,
                                     miss_ng, lay->miss_tokens, lay->miss_weights, lay->miss_slots,
                                     m.num_experts_per_tok, lay->latent_cpu_slots, false);
                    cpu_pool_->wait_only();
                    doorbell_host_done_store(lay, win_seq);
                } else {
                    model_.expert_cache().hits += static_cast<uint64_t>(n_pairs);
                }
            }
            }
            if (cudaMemcpyAsync(draft_ids_, d_draft_ids_ + 1, static_cast<size_t>(steps) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
                cudaMemcpyAsync(h_draft_lp_, d_draft_lp_,
                                static_cast<size_t>(steps) * moengine::kernels::kLogprobStride * sizeof(float),
                                cudaMemcpyDeviceToHost, cu) != cudaSuccess) {
                return {model::Status::Error, "nemochonk: draft readback failed"};
            }
            draft_n_ = steps;
            return {};
        }
    }

    for (int d = 1; d <= steps; ++d) {
        float* next_h = ((d - 1) % 2 == 0) ? d_mtp_h_a_ : d_mtp_h_b_;
        run_mtp_step(d, cur_h, pos - 1 + (d - 1), next_h);
        cur_h = next_h;
    }
    if (cudaMemcpyAsync(draft_ids_, d_draft_ids_ + 1, static_cast<size_t>(steps) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
        cudaMemcpyAsync(h_draft_lp_, d_draft_lp_,
                        static_cast<size_t>(steps) * moengine::kernels::kLogprobStride * sizeof(float),
                        cudaMemcpyDeviceToHost, cu) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: draft readback failed"};
    }
    draft_n_ = steps;
    return {};
}

model::Result NemochonkSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    if (model_.dflash2_enabled()) {
        n = 0;
        if (draft_n_ > 0) {
            const int cap = std::min(max_n, max_draft());
            if (dflash2_stored_) {
                n = std::min(draft_n_, cap);
                for (int i = 0; i < n; ++i) {
                    ids[i] = draft_ids_[i];
                    if (conf) conf[i] = draft_conf_[i];
                }
                dflash2_stored_ = false;
            } else {
                n = model_.dflash2().take(static_cast<cudaStream_t>(stream_), ids, conf, cap);
                n = std::min(n, draft_n_);
                for (int i = 0; i < n; ++i) {
                    draft_ids_[i] = ids[i];
                    draft_conf_[i] = conf ? conf[i] : 0.0f;
                }
                if (d_df_draft_ids_ != nullptr && n > 0) {
                    if (cudaMemcpyAsync(d_df_draft_ids_, draft_ids_, static_cast<size_t>(n) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream_)) != cudaSuccess) {
                        draft_n_ = 0;
                        return {model::Status::Error, "nemochonk: dflash2 draft H2D copy failed"};
                    }
                }
            }
        }
        draft_n_ = 0;
        return {};
    }
    n = std::min(draft_n_, max_n);
    if (n > 0) {
        cudaStream_t cu = static_cast<cudaStream_t>(stream_);
        if (cudaStreamSynchronize(cu) != cudaSuccess) {
            draft_n_ = 0;
            n = 0;
            return {model::Status::Error, "nemochonk: draft_end stream sync failed"};
        }
        for (int i = 0; i < n; ++i) {
            ids[i] = draft_ids_[i];
            if (conf) conf[i] = std::exp(h_draft_lp_[static_cast<size_t>(i) * moengine::kernels::kLogprobStride]);
        }
    }
    draft_n_ = 0;
    return {};
}


}  // namespace moengine::models::nemochonk
