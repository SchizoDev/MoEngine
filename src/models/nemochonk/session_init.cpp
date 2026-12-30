// src/models/nemochonk/session_init.cpp - NemochonkSession lifecycle, init, host-KV staging, and reset.
#include "models/nemochonk/session_internal.hpp"

namespace moengine::models::nemochonk {

NemochonkSession::NemochonkSession(NemochonkModel& model, int64_t max_ctx) : model_(model), max_ctx_(max_ctx) {
    model_.register_kv_session(this);
}

void NemochonkSession::invalidate_kv_graphs() {
    for (int t = 0; t <= kMaxSpecWindow; ++t) {
        for (int s = 0; s < 2; ++s) {
            for (int b = 0; b < kDecodeCtxBuckets; ++b) {
                if (decode_graphs_[t][s][b]) {
                    cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(decode_graphs_[t][s][b]));
                    decode_graphs_[t][s][b] = nullptr;
                }
                graph_capture_failed_[t][s][b] = false;
            }
        }
    }
    for (int d = 0; d < kMaxSpecWindow; ++d) {
        for (int b = 0; b < kDecodeCtxBuckets; ++b) {
            if (mtp_graphs_[d][b]) {
                cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(mtp_graphs_[d][b]));
                mtp_graphs_[d][b] = nullptr;
            }
            mtp_graph_failed_[d][b] = false;
        }
    }
}

void NemochonkSession::release_prefill_staging() {
    if (d_prefill_act_) {
        if (stream_) {
            if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)) != cudaSuccess) {
                (void) cudaGetLastError();
            }
        }
        cudaFree(d_prefill_act_);
        d_prefill_act_ = nullptr;
        d_prefill_act_bytes_ = 0;
    }
    packed_fmt_ = PackFmt::None;
    packed_cols_ = 0;
    packed_T_ = 0;
    model_.reclaim_vram_from_kv();
}

const kernels::DsaHostKvStage* NemochonkSession::ensure_host_kv_staging() {
    NemochonkSession* owner = shared_owner_ ? shared_owner_ : this;
    if (owner != this) return owner->ensure_host_kv_staging();
    if (host_kv_stage_.kv != nullptr) return &host_kv_stage_;

    const auto& m = model_.meta();
    if (m.head_dim != 256 || m.n_heads > 16 || max_ctx_ <= 0 || m.dsa_topk <= 0) return nullptr;
    const size_t row_bytes = dsa_kv_row_bytes(m.head_dim, model_.main_kv_bf16());
    const size_t kv_bytes = static_cast<size_t>(kHostKvStageCap) * row_bytes;
    const size_t stamp_bytes = static_cast<size_t>(max_ctx_) * sizeof(uint32_t);
    const size_t remap_bytes = static_cast<size_t>(max_ctx_) * sizeof(int32_t);
    const size_t keys_bytes = static_cast<size_t>(kHostKvStageCap) * sizeof(int32_t);
    const size_t kseg_bytes = static_cast<size_t>(kHostKvStageCap) * sizeof(int32_t);
    const size_t meta_bytes = 2u * sizeof(uint32_t);
    const size_t topk_bytes = static_cast<size_t>(kHostKvStageMaxRows) * static_cast<size_t>(m.dsa_topk) * sizeof(int32_t);
    const size_t need = kv_bytes + stamp_bytes + remap_bytes + keys_bytes + kseg_bytes + meta_bytes + topk_bytes;

    if (!model_.lend_vram_for_kv(need)) {
        model_.reclaim_vram_from_kv();
        return nullptr;
    }

    kernels::DsaHostKvStage st{};
    bool ok = true;
    ok = ok && dev_alloc(st.kv, kv_bytes);
    ok = ok && dev_alloc(st.stamp, static_cast<size_t>(max_ctx_));
    ok = ok && dev_alloc(st.remap, static_cast<size_t>(max_ctx_));
    ok = ok && dev_alloc(st.keys, static_cast<size_t>(kHostKvStageCap));
    ok = ok && dev_alloc(st.key_seg, static_cast<size_t>(kHostKvStageCap));
    ok = ok && dev_alloc(st.meta, 2u);
    ok = ok && dev_alloc(st.topk_out, static_cast<size_t>(kHostKvStageMaxRows) * static_cast<size_t>(m.dsa_topk));
    if (ok) {
        cudaStream_t cu = static_cast<cudaStream_t>(stream_);
        ok = ok && (cudaMemsetAsync(st.stamp, 0, stamp_bytes, cu) == cudaSuccess);
        ok = ok && (cudaMemsetAsync(st.meta, 0, meta_bytes, cu) == cudaSuccess);
    }
    if (!ok) {
        (void) cudaGetLastError();
        dev_free(st.kv);
        dev_free(st.stamp);
        dev_free(st.remap);
        dev_free(st.keys);
        dev_free(st.key_seg);
        dev_free(st.meta);
        dev_free(st.topk_out);
        model_.reclaim_vram_from_kv();
        return nullptr;
    }
    st.cap = kHostKvStageCap;
    st.max_ctx = static_cast<int>(max_ctx_);
    st.max_rows = kHostKvStageMaxRows;
    host_kv_stage_ = st;
    host_kv_stage_bytes_ = need;
    // Invalidate any KV graphs captured before host staging was enabled, and push any expert-cache table
    // evictions caused by lend_vram_for_kv(need) before subsequent kernels read d_expert_table_.
    model_.invalidate_all_kv_graphs();
    model_.expert_cache().sync_device_table(stream_);
    moengine::log::info("moengine nemochonk", "host-KV VRAM stage enabled: %d rows (%.1f MiB)", kHostKvStageCap,
                        static_cast<double>(need) / 1048576.0);
    return &host_kv_stage_;
}

void NemochonkSession::release_host_kv_staging() {
    NemochonkSession* owner = shared_owner_ ? shared_owner_ : this;
    if (owner != this) {
        owner->release_host_kv_staging();
        return;
    }
    if (host_kv_stage_.kv == nullptr) return;
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
    }
    model_.invalidate_all_kv_graphs();
    dev_free(host_kv_stage_.kv);
    dev_free(host_kv_stage_.stamp);
    dev_free(host_kv_stage_.remap);
    dev_free(host_kv_stage_.keys);
    dev_free(host_kv_stage_.key_seg);
    dev_free(host_kv_stage_.meta);
    dev_free(host_kv_stage_.topk_out);
    host_kv_stage_ = {};
    host_kv_stage_bytes_ = 0;
    model_.reclaim_vram_from_kv();
}

NemochonkSession::~NemochonkSession() {
    model_.unregister_kv_session(this);
    if (owns_shared_) {
        if (h_doorbell_) __atomic_store_n(&h_doorbell_->abort_flag, 1u, __ATOMIC_RELEASE);
        model_.clear_shared_owner_for(this);
    }
    auto sync_stream_quiet = [](void* s) {
        if (s && cudaStreamSynchronize(static_cast<cudaStream_t>(s)) != cudaSuccess) {
            (void) cudaGetLastError();
        }
    };
    sync_stream_quiet(stream_);
    sync_stream_quiet(copy_stream_);
    sync_stream_quiet(moe_stream_);
    sync_stream_quiet(side_stream_);
    if (owns_shared_ && cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
    }
    invalidate_kv_graphs();
    for (int mode = 0; mode < 2; ++mode) {
        for (int k = 1; k <= kMaxSpecWindow; ++k) {
            if (gdp_replay_graphs_[mode][k]) {
                cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(gdp_replay_graphs_[mode][k]));
                gdp_replay_graphs_[mode][k] = nullptr;
            }
        }
    }
    cpu_pool_.reset();
    mmq_ctx_.reset();
    if (shared_owner_ != nullptr && shared_owner_->gdp_ssm_win_owner_ == this) {
        shared_owner_->gdp_ssm_win_owner_ = nullptr;
    }
    dev_free(gdp_conv_state_);
    dev_free(gdp_ssm_state_);
    dev_free(gdp_rec_in_);
    dev_free(gdp_rec_decay_);
    dev_free(gdp_rec_beta_);
    dev_free(d_logits_);
    dev_free(d_pick_);
    host_free(h_pick_);
    dev_free(d_bias_);
    dev_free(d_mask_);
    dev_free(d_history_);
    dev_free(d_last_hidden_);
    dev_free(d_draft_ids_);
    dev_free(d_mtp_h_carry_);
    dev_free(d_draft_lp_);
    host_free(h_draft_lp_);
    dev_free(d_df_draft_ids_);
    dev_free(d_df_q_ids_);
    dev_free(d_df_q_p_);
    if (d_prefill_act_) cudaFree(d_prefill_act_);
    d_prefill_act_ = nullptr;
    dev_free(d_dense_bounds_);
    dev_free(d_dense_blk_);
    if (!owns_shared_) return;
    release_host_kv_staging();

    dev_free(d_batch_logits_);
    dev_free(d_batch_last_hidden_);
    dev_free(d_seg_pos_);
    host_free(h_seg_pos_);
    host_free(batch_ptr_tables_host_);
    dev_free(batch_ptr_tables_dev_);
    batch_ptr_tables_bytes_ = 0;
    if (h_doorbell_) cudaFreeHost(h_doorbell_);
    dev_free(d_hit_ng_);
    dev_free(d_win_id_);
    dev_free(d_pos_);
    host_free(h_win_id_);
    host_free(h_pos_);
    dev_free(d_emb_bf16_);
    dev_free(d_lp_picks_);
    dev_free(d_lp_out_);
    dev_free(d_lp_scr_);
    dev_free(d_emb_f32_);
    dev_free(d_emb_tok_);
    dev_free(d_streams_);
    dev_free(d_normed_);
    dev_free(d_shortcut_normed_);
    dev_free(d_mixer_out_);
    dev_free(d_ffn_out_);
    dev_free(d_shared_out_);
    dev_free(d_gdp_qkv_in_);
    dev_free(d_gdp_qkv_out_);
    dev_free(d_gdp_gate_);
    dev_free(d_gdp_decay_);
    dev_free(d_gdp_beta_);
    dev_free(d_gdp_y_);
    dev_free(d_gdp_ynorm_);
    dev_free(d_gdp_prep_);
    dev_free(d_dsa_q_);
    dev_free(d_dsa_k_);
    dev_free(d_dsa_v_);
    dev_free(d_dsa_out_);
    dev_free(d_idx_q_in_);
    dev_free(d_idx_q_);
    dev_free(d_idx_k_);
    dev_free(d_idx_k_norm_);
    dev_free(d_idx_w_);
    dev_free(d_idx_scores_);
    dev_free(d_dsa_sel_);
    dev_free(d_dsa_mqa_scratch_);
    dev_free(d_topk_idx_);
    dev_free(d_topk_cnt_);
    dev_free(d_dense_h_);
    dev_free(d_router_logits_);
    dev_free(d_router_ids_);
    dev_free(d_router_w_);
    dev_free(d_latent_in_);
    dev_free(d_latent_out_);
    dev_free(d_latent_cpu_);
    dev_free(d_latent_norm_);
    if (d_x_q8_1_) cudaFree(d_x_q8_1_);
    if (d_h_q8_1_) cudaFree(d_h_q8_1_);
    dev_free(d_grp_blobs_);
    dev_free(d_grp_w2_blobs_);
    dev_free(d_grp_offsets_);
    dev_free(d_grp_tokens_);
    dev_free(d_grp_slots_);
    dev_free(d_grp_weights_);
    dev_free(d_exp_plan_ptr_);
    dev_free(d_exp_plan_start_);
    dev_free(d_exp_plan_ng_);
    dev_free(d_exp_plan_dst_);
    dev_free(d_exp_plan_tok_);
    if (d_exp_scratch_) cudaFree(d_exp_scratch_);
    d_exp_scratch_ = nullptr;
    dev_free(d_experts_out_);
    dev_free(d_prefill_slots_);
    if (d_mmq_xq_) cudaFree(d_mmq_xq_);
    dev_free(d_mmq_h_);
    if (d_mmq_hq_) cudaFree(d_mmq_hq_);
    dev_free(d_mmq_out_);
    dev_free(d_mmq_iota_);
    dev_free(d_mmq_bounds_);
    dev_free(d_mxfp8_blk_);
    host_free(h_mmq_bounds_);
    if (cublas_) cublasDestroy(static_cast<cublasHandle_t>(cublas_));
    if (d_cublas_ws_) cudaFree(d_cublas_ws_);
    dev_free(d_bf16_act_);
    if (cublas_side_) cublasDestroy(static_cast<cublasHandle_t>(cublas_side_));
    if (d_cublas_ws_side_) cudaFree(d_cublas_ws_side_);
    dev_free(d_bf16_act_side_);
    host_free(h_router_ids_);
    host_free(h_router_w_);
    host_free(h_grp_blobs_);
    host_free(h_grp_w2_blobs_);
    host_free(h_grp_offsets_);
    host_free(h_grp_tokens_);
    host_free(h_grp_slots_);
    host_free(h_grp_weights_);
    host_free(h_latent_in_);
    host_free(h_cpu_latent_);
    for (int i = 0; i < 2; ++i) {
        host_free(h_emb_stage_[i]);
        if (emb_stage_ev_[i]) cudaEventDestroy(static_cast<cudaEvent_t>(emb_stage_ev_[i]));
        emb_stage_ev_[i] = nullptr;
    }
    host_free(h_emb_tok_);
    dev_free(d_stream_ring_);
    for (int i = 0; i < 2; ++i) {
        if (ring_copy_ev_[i]) cudaEventDestroy(static_cast<cudaEvent_t>(ring_copy_ev_[i]));
        if (ring_comp_ev_[i]) cudaEventDestroy(static_cast<cudaEvent_t>(ring_comp_ev_[i]));
        dev_free(d_ring_blobs_[i]);
        dev_free(d_ring_w2_blobs_[i]);
        dev_free(d_ring_offsets_[i]);
        dev_free(d_ring_tokens_[i]);
        dev_free(d_ring_slots_[i]);
        dev_free(d_ring_weights_[i]);
        host_free(h_ring_blobs_[i]);
        host_free(h_ring_w2_blobs_[i]);
        host_free(h_ring_offsets_[i]);
        host_free(h_ring_tokens_[i]);
        host_free(h_ring_slots_[i]);
        host_free(h_ring_weights_[i]);
    }
    dev_free(gdp_ssm_win_);
    dev_free(d_mtp_cat_);
    dev_free(d_mtp_x_);
    dev_free(d_mtp_res_);
    dev_free(d_mtp_h_in_);
    dev_free(d_mtp_h_a_);
    dev_free(d_mtp_h_b_);
    dev_free(d_mtp_prompt_cat_);
    dev_free(d_pre_norm_h_);
    dev_free(d_mtp_pos_);
    host_free(h_mtp_pos_);
    dev_free(d_draft_lp_scr_);
    dev_free(d_tap_tmp_);
    if (d_wgemm_act_) cudaFree(d_wgemm_act_);
    if (d_mx_screen_scratch_) cudaFree(d_mx_screen_scratch_);
    if (d_screen_q8_) cudaFree(d_screen_q8_);
    if (moe_done_event_) cudaEventDestroy(static_cast<cudaEvent_t>(moe_done_event_));
    if (moe_stream_) cudaStreamDestroy(static_cast<cudaStream_t>(moe_stream_));
    if (side_fork_ev_) cudaEventDestroy(static_cast<cudaEvent_t>(side_fork_ev_));
    if (side_join_ev_) cudaEventDestroy(static_cast<cudaEvent_t>(side_join_ev_));
    if (side_stream_) cudaStreamDestroy(static_cast<cudaStream_t>(side_stream_));
    if (copy_event_) cudaEventDestroy(static_cast<cudaEvent_t>(copy_event_));
    if (copy_stream_) cudaStreamDestroy(static_cast<cudaStream_t>(copy_stream_));
    if (stream_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
}

model::Result NemochonkSession::set_slot_modifier(int32_t b, const core::SlotModifier& mod, core::ModifierTable& table,
                                                  const core::SteeringBank& steering, const core::LoraPool& loras,
                                                  float lora_scale) {
    (void)loras;
    (void)lora_scale;
    if (b < 0 || b >= table.capacity()) {
        return {model::Status::Error, "nemochonk: a modifier of a slot this model does not have"};
    }
    if (mod.lora_id >= 0) {
        return {model::Status::Error, "nemochonk: LoRA adapters are not supported on this model yet"};
    }
    if (mod.steer_id >= 0 && steering.get(mod.steer_id) == nullptr) {
        return {model::Status::Error, "nemochonk: the steering set this slot names is not loaded"};
    }
    const SteeringGpuTable* table_ptr = nullptr;
    if (mod.steer_id >= 0 && mod.steer_alpha != 0.0f) {
        model::Result r = model_.ensure_steering_gpu(mod.steer_id, steering);
        if (!r.ok()) return r;
        table_ptr = model_.steering_gpu(mod.steer_id);
        if (table_ptr == nullptr) {
            return {model::Status::Error, "nemochonk: the steering set did not reach the card"};
        }
    }
    steer_mod_ = mod;
    steer_table_ = table_ptr;
    return {};
}


model::Result NemochonkSession::init(NemochonkSession* shared_owner) {
    const auto& m = model_.meta();
    const int q_dim = m.gdp_n_qk_heads * m.gdp_qk_head_dim;
    const int k_dim = m.gdp_n_qk_heads * m.gdp_num_householder * m.gdp_qk_head_dim;
    const int v_dim = m.gdp_n_v_heads * m.gdp_num_householder * m.gdp_v_head_dim;
    const int gdp_ch = q_dim + k_dim + v_dim;
    const int gdp_out = m.gdp_n_v_heads * m.gdp_v_head_dim;

    bool ok = true;
    std::string kv_open_err;
    auto open_kv = [&](core::ElasticArray& array, uint64_t bytes) {
        if (!array.open(bytes, kv_open_err, 1)) return false;
        if (model_.kv_budget_active() && array.plain()) {
            kv_open_err = "nemochonk: KV budget caps require VMM-backed elastic arrays; the whole-cudaMalloc fallback cannot honor them";
            return false;
        }
        return true;
    };
    // Per-conversation persistent state (always owned per slot; pow2-scaled FP8 DSA KV + indexer K for main
    // layers, BF16 KV for the MTP layer).
    ok = ok && dev_alloc(gdp_conv_state_, static_cast<size_t>(m.n_gdp) * gdp_ch * (m.gdp_conv_kernel - 1));
    ok = ok && dev_alloc(gdp_ssm_state_,
                         static_cast<size_t>(m.n_gdp) * m.gdp_n_v_heads * m.gdp_v_head_dim * m.gdp_qk_head_dim);
    if (m.n_gdp > 0) {
        ok = ok && dev_alloc(gdp_rec_in_, static_cast<size_t>(m.n_gdp) * kMaxSpecWindow * gdp_ch);
        ok = ok && dev_alloc(gdp_rec_decay_, static_cast<size_t>(m.n_gdp) * kMaxSpecWindow * m.gdp_n_v_heads);
        ok = ok && dev_alloc(gdp_rec_beta_, static_cast<size_t>(m.n_gdp) * kMaxSpecWindow * m.gdp_n_v_heads *
                                                m.gdp_num_householder);
    }
    shared_owner_ = shared_owner != nullptr ? shared_owner : this;
    const uint64_t kv_layer_bytes =
        static_cast<uint64_t>(max_ctx_) * static_cast<uint64_t>(dsa_kv_row_bytes(m.head_dim, model_.main_kv_bf16()));
    const uint64_t mtp_kv_layer_bytes =
        static_cast<uint64_t>(max_ctx_) * static_cast<uint64_t>(dsa_kv_row_bytes(m.head_dim, model_.mtp_kv_bf16()));
    const uint64_t idx_layer_bytes =
        static_cast<uint64_t>(max_ctx_) * static_cast<uint64_t>(dsa_idx_row_bytes(m.dsa_head_dim, model_.main_idx_bf16()));
    const uint64_t mtp_idx_layer_bytes =
        static_cast<uint64_t>(max_ctx_) * static_cast<uint64_t>(dsa_idx_row_bytes(m.dsa_head_dim, model_.mtp_idx_bf16()));
    if (ok) {
        dsa_kv_arrays_ = std::vector<core::ElasticArray>(static_cast<size_t>(m.n_dsa));
        dsa_idx_k_arrays_ = std::vector<core::ElasticArray>(static_cast<size_t>(m.n_dsa));
        for (int i = 0; i < m.n_dsa; ++i) {
            if (!open_kv(dsa_kv_arrays_[static_cast<size_t>(i)], kv_layer_bytes) ||
                !open_kv(dsa_idx_k_arrays_[static_cast<size_t>(i)], idx_layer_bytes)) {
                ok = false;
                break;
            }
        }
    }
    // Reserve virtual address space (0 physical RAM) for pinned UVA host-RAM DSA KV spillover.
    // 4 MiB chunks keep incremental commitment tight across 8 layers while staying page-aligned for CUDA UVA.
    constexpr uint64_t kHostKvChunkBytes = 4ull << 20;
    if (ok && m.n_dsa > 0) {
        std::string herr;
        bool host_ok = true;
        dsa_kv_host_arrays_.clear();
        dsa_kv_host_arrays_.reserve(static_cast<size_t>(m.n_dsa));
        for (int i = 0; i < m.n_dsa; ++i) {
            auto arr = std::make_unique<core::ElasticHostArray>();
            if (!arr->open(kv_layer_bytes, herr, kHostKvChunkBytes)) {
                host_ok = false;
                break;
            }
            dsa_kv_host_arrays_.push_back(std::move(arr));
        }
        if (host_ok && model_.mtp_enabled()) {
            if (!mtp_kv_host_array_.open(mtp_kv_layer_bytes, herr, kHostKvChunkBytes)) {
                host_ok = false;
            }
        }
        if (host_ok) {
            host_kv_opened_ = true;
        } else {
            dsa_kv_host_arrays_.clear();
            host_kv_opened_ = false;
            moengine::log::info("moengine nemochonk", "hybrid host KV unavailable (VRAM-only): %s", herr.c_str());
        }
    }
    logit_rows_ = std::max(model_.spec_window(), 4);
    ok = ok && dev_alloc(d_logits_, static_cast<size_t>(logit_rows_) * m.vocab_size);
    ok = ok && dev_alloc(d_pick_, static_cast<size_t>(kMaxSpecWindow));
    ok = ok && host_alloc(h_pick_, static_cast<size_t>(kMaxSpecWindow));
    if (model_.dflash2_enabled()) {
        const int top_k = model_.dflash2().config().top_k;
        ok = ok && dev_alloc(d_df_draft_ids_, static_cast<size_t>(kMaxSpecWindow));
        ok = ok && dev_alloc(d_df_q_ids_, static_cast<size_t>(kMaxSpecWindow) * static_cast<size_t>(top_k));
        ok = ok && dev_alloc(d_df_q_p_, static_cast<size_t>(kMaxSpecWindow) * static_cast<size_t>(top_k));
    }
    ok = ok && dev_alloc(d_dense_bounds_, 2);
    ok = ok && dev_alloc(d_dense_blk_, 2);
    if (model_.mtp_enabled()) {
        ok = ok && dev_alloc(d_last_hidden_, static_cast<size_t>(model_.spec_window()) * m.dim);
        ok = ok && dev_alloc(d_draft_ids_, static_cast<size_t>(kMaxSpecWindow));
        ok = ok && dev_alloc(d_mtp_h_carry_, static_cast<size_t>(m.dim));
        ok = ok && dev_alloc(d_draft_lp_,
                             static_cast<size_t>(kMaxSpecWindow) * moengine::kernels::kLogprobStride);
        ok = ok && host_alloc(h_draft_lp_,
                              static_cast<size_t>(kMaxSpecWindow) * moengine::kernels::kLogprobStride);
        if (ok && (!open_kv(mtp_kv_array_, mtp_kv_layer_bytes) ||
                   !open_kv(mtp_idx_k_array_, mtp_idx_layer_bytes))) {
            ok = false;
        }
    }

    if (shared_owner != nullptr) {
        owns_shared_ = false;
        stream_ = shared_owner->stream_;
        prefill_cap_ = shared_owner->prefill_cap_;
        copy_stream_ = shared_owner->copy_stream_;
        copy_event_ = shared_owner->copy_event_;
        moe_stream_ = shared_owner->moe_stream_;
        moe_done_event_ = shared_owner->moe_done_event_;
        side_stream_ = shared_owner->side_stream_;
        side_fork_ev_ = shared_owner->side_fork_ev_;
        side_join_ev_ = shared_owner->side_join_ev_;
        d_wgemm_act_ = shared_owner->d_wgemm_act_;
        d_mx_screen_scratch_ = shared_owner->d_mx_screen_scratch_;
        d_screen_q8_ = shared_owner->d_screen_q8_;
        d_tap_tmp_ = shared_owner->d_tap_tmp_;
        d_emb_bf16_ = shared_owner->d_emb_bf16_;
        d_emb_f32_ = shared_owner->d_emb_f32_;
        d_emb_tok_ = shared_owner->d_emb_tok_;
        d_streams_ = shared_owner->d_streams_;
        d_normed_ = shared_owner->d_normed_;
        d_shortcut_normed_ = shared_owner->d_shortcut_normed_;
        d_mixer_out_ = shared_owner->d_mixer_out_;
        d_ffn_out_ = shared_owner->d_ffn_out_;
        d_shared_out_ = shared_owner->d_shared_out_;
        d_gdp_qkv_in_ = shared_owner->d_gdp_qkv_in_;
        d_gdp_qkv_out_ = shared_owner->d_gdp_qkv_out_;
        d_gdp_gate_ = shared_owner->d_gdp_gate_;
        d_gdp_decay_ = shared_owner->d_gdp_decay_;
        d_gdp_beta_ = shared_owner->d_gdp_beta_;
        d_gdp_y_ = shared_owner->d_gdp_y_;
        d_gdp_ynorm_ = shared_owner->d_gdp_ynorm_;
        d_gdp_prep_ = shared_owner->d_gdp_prep_;
        d_dsa_q_ = shared_owner->d_dsa_q_;
        d_dsa_k_ = shared_owner->d_dsa_k_;
        d_dsa_v_ = shared_owner->d_dsa_v_;
        d_dsa_out_ = shared_owner->d_dsa_out_;
        d_idx_q_in_ = shared_owner->d_idx_q_in_;
        d_idx_q_ = shared_owner->d_idx_q_;
        d_idx_k_ = shared_owner->d_idx_k_;
        d_idx_k_norm_ = shared_owner->d_idx_k_norm_;
        d_idx_w_ = shared_owner->d_idx_w_;
        d_idx_scores_ = shared_owner->d_idx_scores_;
        d_dsa_sel_ = shared_owner->d_dsa_sel_;
        d_dsa_mqa_scratch_ = shared_owner->d_dsa_mqa_scratch_;
        d_topk_idx_ = shared_owner->d_topk_idx_;
        d_topk_cnt_ = shared_owner->d_topk_cnt_;
        d_dense_h_ = shared_owner->d_dense_h_;
        d_router_logits_ = shared_owner->d_router_logits_;
        d_router_ids_ = shared_owner->d_router_ids_;
        d_router_w_ = shared_owner->d_router_w_;
        d_latent_in_ = shared_owner->d_latent_in_;
        d_latent_out_ = shared_owner->d_latent_out_;
        d_latent_cpu_ = shared_owner->d_latent_cpu_;
        d_latent_norm_ = shared_owner->d_latent_norm_;
        d_x_q8_1_ = shared_owner->d_x_q8_1_;
        d_h_q8_1_ = shared_owner->d_h_q8_1_;
        d_grp_blobs_ = shared_owner->d_grp_blobs_;
        d_grp_w2_blobs_ = shared_owner->d_grp_w2_blobs_;
        d_grp_offsets_ = shared_owner->d_grp_offsets_;
        d_grp_tokens_ = shared_owner->d_grp_tokens_;
        d_grp_slots_ = shared_owner->d_grp_slots_;
        d_grp_weights_ = shared_owner->d_grp_weights_;
        max_staged_pairs_ = shared_owner->max_staged_pairs_;
        d_exp_plan_ptr_ = shared_owner->d_exp_plan_ptr_;
        d_exp_plan_start_ = shared_owner->d_exp_plan_start_;
        d_exp_plan_ng_ = shared_owner->d_exp_plan_ng_;
        d_exp_plan_dst_ = shared_owner->d_exp_plan_dst_;
        d_exp_plan_tok_ = shared_owner->d_exp_plan_tok_;
        d_exp_scratch_ = shared_owner->d_exp_scratch_;
        d_experts_out_ = shared_owner->d_experts_out_;
        d_prefill_slots_ = shared_owner->d_prefill_slots_;
        mmq_ctx_ = shared_owner->mmq_ctx_;
        mmq_ok_ = shared_owner->mmq_ok_;
        d_mmq_xq_ = shared_owner->d_mmq_xq_;
        d_mmq_h_ = shared_owner->d_mmq_h_;
        d_mmq_hq_ = shared_owner->d_mmq_hq_;
        d_mmq_out_ = shared_owner->d_mmq_out_;
        d_mmq_iota_ = shared_owner->d_mmq_iota_;
        d_mmq_bounds_ = shared_owner->d_mmq_bounds_;
        d_mxfp8_blk_ = shared_owner->d_mxfp8_blk_;
        h_mmq_bounds_ = shared_owner->h_mmq_bounds_;
        cublas_ = shared_owner->cublas_;
        d_cublas_ws_ = shared_owner->d_cublas_ws_;
        d_bf16_act_ = shared_owner->d_bf16_act_;
        cublas_side_ = shared_owner->cublas_side_;
        d_cublas_ws_side_ = shared_owner->d_cublas_ws_side_;
        d_bf16_act_side_ = shared_owner->d_bf16_act_side_;
        fork_moe_ok_ = shared_owner->fork_moe_ok_;
        h_router_ids_ = shared_owner->h_router_ids_;
        h_router_w_ = shared_owner->h_router_w_;
        h_grp_blobs_ = shared_owner->h_grp_blobs_;
        h_grp_w2_blobs_ = shared_owner->h_grp_w2_blobs_;
        h_grp_offsets_ = shared_owner->h_grp_offsets_;
        h_grp_tokens_ = shared_owner->h_grp_tokens_;
        h_grp_slots_ = shared_owner->h_grp_slots_;
        h_grp_weights_ = shared_owner->h_grp_weights_;
        h_latent_in_ = shared_owner->h_latent_in_;
        h_cpu_latent_ = shared_owner->h_cpu_latent_;
        h_emb_stage_[0] = shared_owner->h_emb_stage_[0];
        h_emb_stage_[1] = shared_owner->h_emb_stage_[1];
        emb_stage_ev_[0] = shared_owner->emb_stage_ev_[0];
        emb_stage_ev_[1] = shared_owner->emb_stage_ev_[1];
        h_emb_tok_ = shared_owner->h_emb_tok_;
        d_stream_ring_ = shared_owner->d_stream_ring_;
        for (int i = 0; i < 2; ++i) {
            ring_copy_ev_[i] = shared_owner->ring_copy_ev_[i];
            ring_comp_ev_[i] = shared_owner->ring_comp_ev_[i];
            d_ring_blobs_[i] = shared_owner->d_ring_blobs_[i];
            d_ring_w2_blobs_[i] = shared_owner->d_ring_w2_blobs_[i];
            d_ring_offsets_[i] = shared_owner->d_ring_offsets_[i];
            d_ring_tokens_[i] = shared_owner->d_ring_tokens_[i];
            d_ring_slots_[i] = shared_owner->d_ring_slots_[i];
            d_ring_weights_[i] = shared_owner->d_ring_weights_[i];
            h_ring_blobs_[i] = shared_owner->h_ring_blobs_[i];
            h_ring_w2_blobs_[i] = shared_owner->h_ring_w2_blobs_[i];
            h_ring_offsets_[i] = shared_owner->h_ring_offsets_[i];
            h_ring_tokens_[i] = shared_owner->h_ring_tokens_[i];
            h_ring_slots_[i] = shared_owner->h_ring_slots_[i];
            h_ring_weights_[i] = shared_owner->h_ring_weights_[i];
        }
        cpu_pool_ = shared_owner->cpu_pool_;
        gdp_ssm_win_ = shared_owner->gdp_ssm_win_;
        d_mtp_cat_ = shared_owner->d_mtp_cat_;
        d_mtp_x_ = shared_owner->d_mtp_x_;
        d_mtp_res_ = shared_owner->d_mtp_res_;
        d_mtp_h_in_ = shared_owner->d_mtp_h_in_;
        d_mtp_h_a_ = shared_owner->d_mtp_h_a_;
        d_mtp_h_b_ = shared_owner->d_mtp_h_b_;
        d_mtp_prompt_cat_ = shared_owner->d_mtp_prompt_cat_;
        d_pre_norm_h_ = shared_owner->d_pre_norm_h_;
        d_mtp_pos_ = shared_owner->d_mtp_pos_;
        h_mtp_pos_ = shared_owner->h_mtp_pos_;
        d_draft_lp_scr_ = shared_owner->d_draft_lp_scr_;
        d_batch_logits_ = shared_owner->d_batch_logits_;
        d_batch_last_hidden_ = shared_owner->d_batch_last_hidden_;
        d_seg_pos_ = shared_owner->d_seg_pos_;
        h_seg_pos_ = shared_owner->h_seg_pos_;
        batch_ptr_tables_dev_ = shared_owner->batch_ptr_tables_dev_;
        batch_ptr_tables_host_ = shared_owner->batch_ptr_tables_host_;
        batch_ptr_tables_bytes_ = shared_owner->batch_ptr_tables_bytes_;
        d_gdp_conv_state_ptrs_ = shared_owner->d_gdp_conv_state_ptrs_;
        d_gdp_ssm_state_ptrs_ = shared_owner->d_gdp_ssm_state_ptrs_;
        d_gdp_rec_in_ptrs_ = shared_owner->d_gdp_rec_in_ptrs_;
        d_gdp_rec_decay_ptrs_ = shared_owner->d_gdp_rec_decay_ptrs_;
        d_gdp_rec_beta_ptrs_ = shared_owner->d_gdp_rec_beta_ptrs_;
        d_dsa_idx_k_ptrs_ = shared_owner->d_dsa_idx_k_ptrs_;
        d_dsa_kv_ptrs_ = shared_owner->d_dsa_kv_ptrs_;
        d_batch_row0_ = shared_owner->d_batch_row0_;
        d_batch_keep_ssm_ = shared_owner->d_batch_keep_ssm_;
        d_mtp_idx_k_ptrs_ = shared_owner->d_mtp_idx_k_ptrs_;
        d_mtp_kv_ptrs_ = shared_owner->d_mtp_kv_ptrs_;
        d_mtp_seg_pos_ = shared_owner->d_mtp_seg_pos_;
        d_mtp_row0_ = shared_owner->d_mtp_row0_;
        h_gdp_conv_state_ptrs_ = shared_owner->h_gdp_conv_state_ptrs_;
        h_gdp_ssm_state_ptrs_ = shared_owner->h_gdp_ssm_state_ptrs_;
        h_gdp_rec_in_ptrs_ = shared_owner->h_gdp_rec_in_ptrs_;
        h_gdp_rec_decay_ptrs_ = shared_owner->h_gdp_rec_decay_ptrs_;
        h_gdp_rec_beta_ptrs_ = shared_owner->h_gdp_rec_beta_ptrs_;
        h_dsa_idx_k_ptrs_ = shared_owner->h_dsa_idx_k_ptrs_;
        h_dsa_kv_ptrs_ = shared_owner->h_dsa_kv_ptrs_;
        h_batch_row0_ = shared_owner->h_batch_row0_;
        h_batch_keep_ssm_ = shared_owner->h_batch_keep_ssm_;
        h_mtp_idx_k_ptrs_ = shared_owner->h_mtp_idx_k_ptrs_;
        h_mtp_kv_ptrs_ = shared_owner->h_mtp_kv_ptrs_;
        h_mtp_seg_pos_ = shared_owner->h_mtp_seg_pos_;
        h_mtp_row0_ = shared_owner->h_mtp_row0_;
        h_doorbell_ = shared_owner->h_doorbell_;
        d_doorbell_ = shared_owner->d_doorbell_;
        d_hit_ng_ = shared_owner->d_hit_ng_;
        d_win_id_ = shared_owner->d_win_id_;
        d_pos_ = shared_owner->d_pos_;
        h_win_id_ = shared_owner->h_win_id_;
        h_pos_ = shared_owner->h_pos_;
    } else {
        owns_shared_ = true;
        cudaStream_t s = nullptr, cs = nullptr, ms = nullptr, side = nullptr;
        cudaEvent_t ev = nullptr, me = nullptr, fev = nullptr, jev = nullptr;
        int prio_least = 0, prio_greatest = 0;
        cudaDeviceGetStreamPriorityRange(&prio_least, &prio_greatest);
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithPriority(&side, cudaStreamNonBlocking, prio_greatest) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&me, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&fev, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&jev, cudaEventDisableTiming) != cudaSuccess) {
            return {model::Status::Error, "nemochonk: cudaStream/Event create failed"};
        }
        stream_ = s;
        copy_stream_ = cs;
        copy_event_ = ev;
        moe_stream_ = ms;
        moe_done_event_ = me;
        side_stream_ = side;
        side_fork_ev_ = fev;
        side_join_ev_ = jev;
        prefill_cap_ = kMaxChunk;
        {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                const uint64_t reserve = model_.vram_reserve();
                const uint64_t avail = free_b > reserve ? free_b - reserve : 0;
                const uint64_t margin = 256ull << 20;
                const uint64_t usable = avail > margin ? avail - margin : 0;
                const uint64_t per_row = sizeof(float) *
                    (static_cast<size_t>(m.num_residuals) * m.dim + 3ull * m.expert_latent_dim +
                     (model_.mtp_enabled() ? static_cast<size_t>(m.dim) : 0ull) +
                     4ull * m.num_experts_per_tok);
                while (prefill_cap_ > kMinChunk && per_row * static_cast<uint64_t>(prefill_cap_) > usable) {
                    prefill_cap_ = std::max(kMinChunk, prefill_cap_ / 2);
                }
            }
        }

        int max_ff = std::max(m.hidden_dim, m.expert_hidden_dim * m.num_shared_experts);
        const int shared_h = m.expert_hidden_dim * m.num_shared_experts;
        const int dsa_q = m.n_heads * m.head_dim;
        const int dsa_idx_q = m.dsa_n_heads * m.dsa_head_dim;
        (void) shared_h;
        (void) dsa_q;
        (void) dsa_idx_q;
        int64_t max_k = std::max({2 * m.dim, max_ff, m.n_heads * m.head_dim, gdp_out, m.expert_latent_dim});
        const size_t act_b = moengine::kernels::native_q8_1_bytes(static_cast<int>(max_k), 16);
        ok = ok && (cudaMalloc(&d_wgemm_act_, act_b) == cudaSuccess);
        if (model_.dflash2_enabled()) {
            ok = ok && dev_alloc(d_tap_tmp_, static_cast<size_t>(Dflash2Drafter::kTapRows) * m.dim);
        }
        if (model_.mtp_enabled() && model_.head_screen() != nullptr) {
            const size_t screen_scratch = moengine::kernels::mx_screen_scratch_bytes(m.vocab_size);
            ok = ok && (cudaMalloc(reinterpret_cast<void**>(&d_mx_screen_scratch_), screen_scratch) == cudaSuccess);
            ok = ok && (cudaMalloc(reinterpret_cast<void**>(&d_screen_q8_),
                                   moengine::kernels::native_q8_1_bytes(m.dim, 1)) == cudaSuccess);
        }

        ok = ok && dev_alloc(d_emb_bf16_, static_cast<size_t>(kSubChunk) * m.dim);
        ok = ok && dev_alloc(d_emb_f32_, static_cast<size_t>(kSubChunk) * m.dim);
        ok = ok && dev_alloc(d_emb_tok_, static_cast<size_t>(kMaxBatchRows));
        ok = ok && dev_alloc(d_batch_logits_, static_cast<size_t>(kMaxBatchRows) * m.vocab_size);
        ok = ok && dev_alloc(d_batch_last_hidden_, static_cast<size_t>(kMaxBatchRows) * m.dim);
        ok = ok && dev_alloc(d_seg_pos_, static_cast<size_t>(kMaxBatchSegs));
        ok = ok && host_alloc(h_seg_pos_, static_cast<size_t>(kMaxBatchSegs));
        {
            const size_t gdp_slots = static_cast<size_t>(m.n_gdp) * kMaxBatchSegs;
            const size_t dsa_slots = static_cast<size_t>(m.n_dsa) * kMaxBatchSegs;
            size_t off = 0;
            const auto carve = [&](size_t bytes) {
                const size_t at = off;
                off += bytes;
                return at;
            };
            const size_t o_conv = carve(gdp_slots * sizeof(float*));
            const size_t o_ssm = carve(gdp_slots * sizeof(float*));
            const size_t o_rec_in = carve(gdp_slots * sizeof(float*));
            const size_t o_rec_decay = carve(gdp_slots * sizeof(float*));
            const size_t o_rec_beta = carve(gdp_slots * sizeof(float*));
            const size_t o_idx_k = carve(dsa_slots * sizeof(uint8_t*));
            const size_t o_kv = carve(dsa_slots * sizeof(uint8_t*));
            const size_t o_row0 = carve((static_cast<size_t>(kMaxBatchSegs) + 1) * sizeof(int32_t));
            const size_t o_keep = carve(static_cast<size_t>(kMaxBatchSegs) * sizeof(uint8_t));
            off = (off + 7u) & ~size_t(7u);
            const size_t mtp_slots = static_cast<size_t>(kMaxMtpDrafts) * kMaxBatchSegs;
            const size_t o_mtp_idx_k = carve(mtp_slots * sizeof(uint8_t*));
            const size_t o_mtp_kv = carve(mtp_slots * sizeof(uint8_t*));
            const size_t o_mtp_pos = carve(mtp_slots * sizeof(int32_t));
            const size_t o_mtp_row0 = carve(static_cast<size_t>(kMaxMtpDrafts) * (kMaxBatchSegs + 1) * sizeof(int32_t));
            batch_ptr_tables_bytes_ = off;
            ok = ok && (cudaMalloc(&batch_ptr_tables_dev_, batch_ptr_tables_bytes_) == cudaSuccess);
            ok = ok && (cudaMallocHost(&batch_ptr_tables_host_, batch_ptr_tables_bytes_) == cudaSuccess);
            if (ok) {
                auto* hb = static_cast<uint8_t*>(batch_ptr_tables_host_);
                auto* db = static_cast<uint8_t*>(batch_ptr_tables_dev_);
                std::memset(hb, 0, batch_ptr_tables_bytes_);
                if (gdp_slots > 0) {
                    h_gdp_conv_state_ptrs_ = reinterpret_cast<float**>(hb + o_conv);
                    h_gdp_ssm_state_ptrs_ = reinterpret_cast<float**>(hb + o_ssm);
                    h_gdp_rec_in_ptrs_ = reinterpret_cast<float**>(hb + o_rec_in);
                    h_gdp_rec_decay_ptrs_ = reinterpret_cast<float**>(hb + o_rec_decay);
                    h_gdp_rec_beta_ptrs_ = reinterpret_cast<float**>(hb + o_rec_beta);
                    d_gdp_conv_state_ptrs_ = reinterpret_cast<float**>(db + o_conv);
                    d_gdp_ssm_state_ptrs_ = reinterpret_cast<float**>(db + o_ssm);
                    d_gdp_rec_in_ptrs_ = reinterpret_cast<float**>(db + o_rec_in);
                    d_gdp_rec_decay_ptrs_ = reinterpret_cast<float**>(db + o_rec_decay);
                    d_gdp_rec_beta_ptrs_ = reinterpret_cast<float**>(db + o_rec_beta);
                }
                if (dsa_slots > 0) {
                    h_dsa_idx_k_ptrs_ = reinterpret_cast<uint8_t**>(hb + o_idx_k);
                    h_dsa_kv_ptrs_ = reinterpret_cast<uint8_t**>(hb + o_kv);
                    d_dsa_idx_k_ptrs_ = reinterpret_cast<uint8_t**>(db + o_idx_k);
                    d_dsa_kv_ptrs_ = reinterpret_cast<uint8_t**>(db + o_kv);
                }
                h_batch_row0_ = reinterpret_cast<int32_t*>(hb + o_row0);
                d_batch_row0_ = reinterpret_cast<int32_t*>(db + o_row0);
                h_batch_keep_ssm_ = reinterpret_cast<uint8_t*>(hb + o_keep);
                d_batch_keep_ssm_ = reinterpret_cast<uint8_t*>(db + o_keep);
                h_mtp_idx_k_ptrs_ = reinterpret_cast<uint8_t**>(hb + o_mtp_idx_k);
                h_mtp_kv_ptrs_ = reinterpret_cast<uint8_t**>(hb + o_mtp_kv);
                h_mtp_seg_pos_ = reinterpret_cast<int32_t*>(hb + o_mtp_pos);
                h_mtp_row0_ = reinterpret_cast<int32_t*>(hb + o_mtp_row0);
                d_mtp_idx_k_ptrs_ = reinterpret_cast<uint8_t**>(db + o_mtp_idx_k);
                d_mtp_kv_ptrs_ = reinterpret_cast<uint8_t**>(db + o_mtp_kv);
                d_mtp_seg_pos_ = reinterpret_cast<int32_t*>(db + o_mtp_pos);
                d_mtp_row0_ = reinterpret_cast<int32_t*>(db + o_mtp_row0);
            }
        }
        ok = ok && dev_alloc(d_normed_, static_cast<size_t>(kSubChunk) * m.dim);
        ok = ok && dev_alloc(d_shortcut_normed_, static_cast<size_t>(kSubChunk) * m.dim);
        ok = ok && dev_alloc(d_mixer_out_, static_cast<size_t>(kSubChunk) * m.dim);
        ok = ok && dev_alloc(d_ffn_out_, static_cast<size_t>(kSubChunk) * m.dim);
        ok = ok && dev_alloc(d_shared_out_, static_cast<size_t>(kSubChunk) * m.dim);

        ok = ok && dev_alloc(d_gdp_qkv_in_, static_cast<size_t>(kSubChunk) * gdp_ch);
        ok = ok && dev_alloc(d_gdp_qkv_out_, static_cast<size_t>(kSubChunk) * gdp_ch);
        ok = ok && dev_alloc(d_gdp_gate_, static_cast<size_t>(kSubChunk) * gdp_out);
        ok = ok && dev_alloc(d_gdp_decay_, static_cast<size_t>(kSubChunk) * m.gdp_n_v_heads);
        ok = ok && dev_alloc(d_gdp_beta_, static_cast<size_t>(kSubChunk) * m.gdp_n_v_heads * m.gdp_num_householder);
        ok = ok && dev_alloc(d_gdp_y_, static_cast<size_t>(kSubChunk) * gdp_out);
        ok = ok && dev_alloc(d_gdp_ynorm_, static_cast<size_t>(kSubChunk) * gdp_out);
        if (m.gdp_qk_head_dim == 128) {
            ok = ok && dev_alloc(d_gdp_prep_, kernels::gdp_prep_scratch_floats(kSubChunk, m.gdp_n_v_heads,
                                                                              m.gdp_qk_head_dim,
                                                                              m.gdp_num_householder));
        }

        ok = ok && dev_alloc(d_dsa_q_, static_cast<size_t>(kSubChunk) * m.n_heads * m.head_dim);
        ok = ok && dev_alloc(d_dsa_k_, static_cast<size_t>(kSubChunk) * m.head_dim);
        ok = ok && dev_alloc(d_dsa_v_, static_cast<size_t>(kSubChunk) * m.head_dim);
        ok = ok && dev_alloc(d_dsa_out_, static_cast<size_t>(kSubChunk) * m.n_heads * m.head_dim);
        ok = ok && dev_alloc(d_idx_q_in_, static_cast<size_t>(kSubChunk) * m.dim);
        ok = ok && dev_alloc(d_idx_q_, static_cast<size_t>(kSubChunk) * m.dsa_n_heads * m.dsa_head_dim);
        ok = ok && dev_alloc(d_idx_k_, static_cast<size_t>(kSubChunk) * m.dsa_head_dim);
        ok = ok && dev_alloc(d_idx_k_norm_, static_cast<size_t>(kSubChunk) * m.dsa_head_dim);
        ok = ok && dev_alloc(d_idx_w_, static_cast<size_t>(kSubChunk) * m.dsa_n_heads);
        ok = ok && dev_alloc(d_idx_scores_, static_cast<size_t>(kernels::kDsaScoreBatch) * max_ctx_);
        ok = ok && dev_alloc(d_dsa_sel_, kernels::dsa_select_scratch_words(kernels::kDsaScoreBatch, m.dsa_topk,
                                                                           max_ctx_));
        ok = ok && dev_alloc(
            d_dsa_mqa_scratch_,
            m.head_dim == 256
                ? kernels::dsa_sparse_mqa_workspace_floats(kernels::kDsaSparseMqaSplitMaxT, m.n_heads, m.dsa_topk,
                                                           m.head_dim)
                : 0);
        ok = ok && dev_alloc(d_topk_idx_, static_cast<size_t>(kSubChunk) * m.dsa_topk);
        ok = ok && dev_alloc(d_topk_cnt_, static_cast<size_t>(kSubChunk));

        ok = ok && dev_alloc(d_dense_h_, static_cast<size_t>(kSubChunk) * max_ff);
        ok = ok && dev_alloc(d_router_logits_, static_cast<size_t>(kSubChunk) * m.num_experts);
        ok = ok && dev_alloc(d_latent_norm_, static_cast<size_t>(kSubChunk) * m.expert_latent_dim);

        const size_t dp4a_pairs = static_cast<size_t>(kDp4aMaxChunk) * m.num_experts_per_tok;
        ok = ok && (cudaMalloc(&d_x_q8_1_, static_cast<size_t>(kDp4aMaxChunk) * (m.expert_latent_dim / 32) * 36) ==
                    cudaSuccess);
        ok = ok && (cudaMalloc(&d_h_q8_1_, dp4a_pairs * (m.expert_hidden_dim / 32) * 36) == cudaSuccess);
        ok = ok && dev_alloc(d_grp_blobs_, static_cast<size_t>(m.num_experts));
        ok = ok && dev_alloc(d_grp_w2_blobs_, static_cast<size_t>(m.num_experts));
        ok = ok && dev_alloc(d_grp_offsets_, static_cast<size_t>(m.num_experts) + 1);
        max_staged_pairs_ = kMaxBatchRows * m.num_experts_per_tok;
        if (ok && staged_expert_shape_ok(m, max_staged_pairs_)) {
            const auto L = staged_expert_layout(m);
            const size_t scratch_b = moengine::kernels::native_expert_scratch_bytes(L, max_staged_pairs_);
            ok = ok && dev_alloc(d_exp_plan_ptr_, static_cast<size_t>(max_staged_pairs_));
            ok = ok && dev_alloc(d_exp_plan_start_, static_cast<size_t>(max_staged_pairs_) + 2);
            ok = ok && dev_alloc(d_exp_plan_ng_, 1);
            ok = ok && dev_alloc(d_exp_plan_dst_, static_cast<size_t>(max_staged_pairs_));
            ok = ok && dev_alloc(d_exp_plan_tok_, static_cast<size_t>(max_staged_pairs_));
            ok = ok && (cudaMalloc(&d_exp_scratch_, scratch_b) == cudaSuccess);
            ok = ok && dev_alloc(d_experts_out_, static_cast<size_t>(max_staged_pairs_) * m.expert_latent_dim);
            if (!ok) max_staged_pairs_ = 0;
        } else {
            max_staged_pairs_ = 0;
        }
        ok = ok && host_alloc(h_grp_blobs_, static_cast<size_t>(m.num_experts));
        ok = ok && host_alloc(h_grp_w2_blobs_, static_cast<size_t>(m.num_experts));
        ok = ok && host_alloc(h_grp_offsets_, static_cast<size_t>(m.num_experts) + 1);
        ok = ok && host_alloc(h_emb_stage_[0], static_cast<size_t>(kSubChunk) * m.dim);
        ok = ok && host_alloc(h_emb_stage_[1], static_cast<size_t>(kSubChunk) * m.dim);
        ok = ok && host_alloc(h_emb_tok_, static_cast<size_t>(kMaxBatchRows));
        for (int i = 0; i < 2; ++i) {
            cudaEvent_t ev = nullptr;
            ok = ok && (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess);
            emb_stage_ev_[i] = ev;
        }

        mmq_ok_ = mmq::built() && mmq::supported(kGgmlTypeMxfp4) && mmq::fits(kGgmlTypeMxfp4, m.expert_hidden_dim) &&
                  mmq::fits(kGgmlTypeMxfp4, m.expert_latent_dim);
        if (mmq_ok_) {
            mmq_ctx_ = std::make_shared<mmq::Context>();
            mmq::load(kGgmlTypeMxfp4, m.expert_hidden_dim);
            mmq::load(kGgmlTypeMxfp4, m.expert_latent_dim);
            const size_t xq_bytes = std::max(mmq::q8_bytes(kMmqMaxRows, m.expert_latent_dim),
                                             moengine::prefill::mxfp8::act_bytes(kMmqMaxRows, m.expert_latent_dim));
            const size_t hq_bytes = std::max(mmq::q8_bytes(kMmqMaxRows, m.expert_hidden_dim),
                                             moengine::prefill::mxfp8::act_bytes(kMmqMaxRows, m.expert_hidden_dim));
            ok = ok && (cudaMalloc(&d_mmq_xq_, xq_bytes) == cudaSuccess);
            ok = ok && dev_alloc(d_mmq_h_, static_cast<size_t>(kMmqMaxRows) * m.expert_hidden_dim);
            ok = ok && (cudaMalloc(&d_mmq_hq_, hq_bytes) == cudaSuccess);
            ok = ok && dev_alloc(d_mmq_out_, static_cast<size_t>(kMmqMaxRows) * m.expert_latent_dim);
            ok = ok && dev_alloc(d_mmq_iota_, static_cast<size_t>(kMmqMaxRows));
            ok = ok && dev_alloc(d_mmq_bounds_, static_cast<size_t>(m.num_experts) + 256);
            ok = ok && dev_alloc(d_mxfp8_blk_, static_cast<size_t>(m.num_experts) + 64);
            ok = ok && host_alloc(h_mmq_bounds_, static_cast<size_t>(m.num_experts) + 256);
            if (ok) {
                mmq::iota(d_mmq_iota_, kMmqMaxRows, stream_);
            }
        }
        {
            cublasHandle_t h = nullptr;
            if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS) {
                cublas_ = h;
                if (cudaMalloc(&d_cublas_ws_, 8ull << 20) != cudaSuccess) {
                    (void) cudaGetLastError();
                    d_cublas_ws_ = nullptr;
                }
                const size_t max_bf16_in = static_cast<size_t>(std::max(m.dim, m.hidden_dim));
                if (!dev_alloc(d_bf16_act_, static_cast<size_t>(kSubChunk) * max_bf16_in)) {
                    (void) cudaGetLastError();
                    d_bf16_act_ = nullptr;
                }
                cublasHandle_t hs = nullptr;
                if (cublasCreate(&hs) == CUBLAS_STATUS_SUCCESS) {
                    cublas_side_ = hs;
                    if (cudaMalloc(&d_cublas_ws_side_, 8ull << 20) != cudaSuccess) {
                        (void) cudaGetLastError();
                        d_cublas_ws_side_ = nullptr;
                    }
                    if (!dev_alloc(d_bf16_act_side_, static_cast<size_t>(kSubChunk) * max_bf16_in)) {
                        (void) cudaGetLastError();
                        d_bf16_act_side_ = nullptr;
                    }
                }
            }
            fork_moe_ok_ = cublas_side_ != nullptr && d_bf16_act_side_ != nullptr;
        }

        ok = ok && dev_alloc(d_stream_ring_, static_cast<size_t>(2 * kRingBatchSize) * m.expert_blob_bytes());
        const size_t ring_max_pairs = static_cast<size_t>(kMmqMaxRows);
        for (int i = 0; i < 2; ++i) {
            cudaEvent_t ce = nullptr, ge = nullptr;
            ok = ok && (cudaEventCreateWithFlags(&ce, cudaEventDisableTiming) == cudaSuccess);
            ok = ok && (cudaEventCreateWithFlags(&ge, cudaEventDisableTiming) == cudaSuccess);
            ring_copy_ev_[i] = ce;
            ring_comp_ev_[i] = ge;
            ok = ok && dev_alloc(d_ring_blobs_[i], static_cast<size_t>(kRingBatchSize));
            ok = ok && dev_alloc(d_ring_w2_blobs_[i], static_cast<size_t>(kRingBatchSize));
            ok = ok && dev_alloc(d_ring_offsets_[i], static_cast<size_t>(kRingBatchSize) + 1);
            ok = ok && dev_alloc(d_ring_tokens_[i], ring_max_pairs);
            ok = ok && dev_alloc(d_ring_slots_[i], ring_max_pairs);
            ok = ok && dev_alloc(d_ring_weights_[i], ring_max_pairs);
            ok = ok && host_alloc(h_ring_blobs_[i], static_cast<size_t>(kRingBatchSize));
            ok = ok && host_alloc(h_ring_w2_blobs_[i], static_cast<size_t>(kRingBatchSize));
            ok = ok && host_alloc(h_ring_offsets_[i], static_cast<size_t>(kRingBatchSize) + 1);
            ok = ok && host_alloc(h_ring_tokens_[i], ring_max_pairs);
            ok = ok && host_alloc(h_ring_slots_[i], ring_max_pairs);
            ok = ok && host_alloc(h_ring_weights_[i], ring_max_pairs);
        }

        ok = ok && dev_alloc(d_hit_ng_, 1);
        ok = ok && dev_alloc(d_win_id_, 1);
        ok = ok && dev_alloc(d_pos_, 1);
        ok = ok && host_alloc(h_win_id_, 1);
        ok = ok && host_alloc(h_pos_, 1);
        if (ok) {
            const cudaError_t hae = cudaHostAlloc(reinterpret_cast<void**>(&h_doorbell_),
                                                  sizeof(kernels::NemochonkDoorbell), cudaHostAllocMapped);
            if (hae == cudaSuccess) {
                std::memset(h_doorbell_, 0, sizeof(kernels::NemochonkDoorbell));
                const cudaError_t gpe = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_doorbell_),
                                                                 h_doorbell_, 0);
                if (gpe != cudaSuccess) {
                    (void) cudaGetLastError();
                    moengine::log::warn("moengine nemochonk",
                                        "doorbell cudaHostGetDevicePointer failed: %s; using eager fallback",
                                        cudaGetErrorString(gpe));
                    cudaFreeHost(h_doorbell_);
                    h_doorbell_ = nullptr;
                    d_doorbell_ = nullptr;
                }
            } else {
                (void) cudaGetLastError();
                moengine::log::warn("moengine nemochonk",
                                    "doorbell cudaHostAlloc failed: %s; using eager fallback",
                                    cudaGetErrorString(hae));
                h_doorbell_ = nullptr;
                d_doorbell_ = nullptr;
            }
        }

        if (m.n_gdp > 0) {
            const size_t ssm_layer_elems =
                static_cast<size_t>(m.gdp_n_v_heads) * m.gdp_v_head_dim * m.gdp_qk_head_dim;
            ok = ok && dev_alloc(gdp_ssm_win_, static_cast<size_t>(m.n_gdp) * ssm_layer_elems);
        }
        if (model_.mtp_enabled()) {
            ok = ok && dev_alloc(d_mtp_cat_, static_cast<size_t>(2) * m.dim);
            ok = ok && dev_alloc(d_mtp_x_, static_cast<size_t>(m.dim));
            ok = ok && dev_alloc(d_mtp_res_, static_cast<size_t>(m.dim));
            ok = ok && dev_alloc(d_mtp_h_in_, static_cast<size_t>(m.dim));
            ok = ok && dev_alloc(d_mtp_h_a_, static_cast<size_t>(m.dim));
            ok = ok && dev_alloc(d_mtp_h_b_, static_cast<size_t>(m.dim));
            ok = ok && dev_alloc(d_mtp_prompt_cat_, static_cast<size_t>(32) * 2 * m.dim);
            ok = ok && dev_alloc(d_mtp_pos_, static_cast<size_t>(kMaxSpecWindow));
            ok = ok && host_alloc(h_mtp_pos_, static_cast<size_t>(kMaxSpecWindow));
            ok = ok && dev_alloc(d_draft_lp_scr_, moengine::kernels::row_logprobs_scratch_floats(1, m.vocab_size));
        }

        int hw = static_cast<int>(std::thread::hardware_concurrency());
        int n_workers = model_.pool_workers() > 0 ? model_.pool_workers() : std::max(1, hw > 8 ? hw - 4 : (hw > 1 ? hw - 1 : 1));
        if (ok) {
            const auto alloc_chunk_buffers = [&]() -> bool {
                const size_t cap = static_cast<size_t>(prefill_cap_);
                const size_t pairs = cap * static_cast<size_t>(m.num_experts_per_tok);
                const size_t cpu_lat_rows =
                    std::max(cap, static_cast<size_t>(kDp4aMaxChunk) * static_cast<size_t>(m.num_experts_per_tok));
                bool lok = true;
                lok = lok && dev_alloc(d_streams_, cap * m.num_residuals * m.dim);
                lok = lok && dev_alloc(d_router_ids_, pairs);
                lok = lok && dev_alloc(d_router_w_, pairs);
                lok = lok && dev_alloc(d_latent_in_, cap * m.expert_latent_dim);
                lok = lok && dev_alloc(d_latent_out_, cap * m.expert_latent_dim);
                lok = lok && dev_alloc(d_latent_cpu_, cpu_lat_rows * m.expert_latent_dim);
                lok = lok && dev_alloc(d_grp_tokens_, pairs);
                lok = lok && dev_alloc(d_grp_slots_, pairs);
                lok = lok && dev_alloc(d_grp_weights_, pairs);
                lok = lok && host_alloc(h_router_ids_, pairs);
                lok = lok && host_alloc(h_router_w_, pairs);
                lok = lok && host_alloc(h_grp_tokens_, pairs);
                lok = lok && host_alloc(h_grp_slots_, pairs);
                lok = lok && host_alloc(h_grp_weights_, pairs);
                lok = lok && dev_alloc(d_prefill_slots_, pairs * static_cast<size_t>(m.expert_latent_dim));
                lok = lok && host_alloc(h_latent_in_, cap * m.expert_latent_dim);
                lok = lok && host_alloc(h_cpu_latent_, cpu_lat_rows * m.expert_latent_dim);
                if (model_.mtp_enabled()) lok = lok && dev_alloc(d_pre_norm_h_, cap * m.dim);
                return lok;
            };
            const auto free_chunk_buffers = [&]() {
                dev_free(d_streams_);
                dev_free(d_router_ids_);
                dev_free(d_router_w_);
                dev_free(d_latent_in_);
                dev_free(d_latent_out_);
                dev_free(d_latent_cpu_);
                dev_free(d_grp_tokens_);
                dev_free(d_grp_slots_);
                dev_free(d_grp_weights_);
                host_free(h_router_ids_);
                host_free(h_router_w_);
                host_free(h_grp_tokens_);
                host_free(h_grp_slots_);
                host_free(h_grp_weights_);
                dev_free(d_prefill_slots_);
                host_free(h_latent_in_);
                host_free(h_cpu_latent_);
                dev_free(d_pre_norm_h_);
            };
            for (;;) {
                if (alloc_chunk_buffers()) break;
                free_chunk_buffers();
                (void) cudaGetLastError();
                if (prefill_cap_ <= kMinChunk) {
                    ok = false;
                    break;
                }
                prefill_cap_ = std::max(kMinChunk, prefill_cap_ / 2);
                moengine::log::warn("moengine nemochonk", "prefill buffers: stepping down to %d rows (VRAM tight)",
                                  prefill_cap_);
            }
        }
        if (ok) {
            cpu_pool_ = std::make_shared<NemochonkCpuPool>(n_workers, prefill_cap_, m.expert_latent_dim,
                                                           m.expert_hidden_dim);
        }
    }

    if (!ok) {
        if (!kv_open_err.empty()) {
            return {model::Status::Error, "nemochonk: elastic KV open failed: " + kv_open_err};
        }
        return {model::Status::Error, "nemochonk: cudaMalloc failed for session buffers"};
    }
    const size_t max_pairs = static_cast<size_t>(prefill_cap_) * m.num_experts_per_tok;
    exp_counts_.resize(static_cast<size_t>(m.num_experts), 0);
    exp_pos_.resize(static_cast<size_t>(m.num_experts), 0);
    sorted_tok_.resize(max_pairs);
    sorted_slot_.resize(max_pairs);
    sorted_w_.resize(max_pairs);
    reset_state();
    return {};
}

void NemochonkSession::reset_state() {
    const auto& m = model_.meta();
    cur_pos_ = 0;
    last_win_pos_ = -1;
    last_window_pos_ = -1;
    mtp_dirty_from_ = 0;
    mtp_pending_T_ = 0;
    dflash2_pending_T_ = 0;
    dflash2_pending_row0_ = 0;
    dflash2_pending_pos_ = 0;
    draft_n_ = 0;
    dflash2_stored_ = false;
    const int q_dim = m.gdp_n_qk_heads * m.gdp_qk_head_dim;
    const int k_dim = m.gdp_n_qk_heads * m.gdp_num_householder * m.gdp_qk_head_dim;
    const int v_dim = m.gdp_n_v_heads * m.gdp_num_householder * m.gdp_v_head_dim;
    const int gdp_ch = q_dim + k_dim + v_dim;
    cudaStream_t s = static_cast<cudaStream_t>(stream_);
    if (gdp_conv_state_) {
        cudaMemsetAsync(gdp_conv_state_, 0,
                        static_cast<size_t>(m.n_gdp) * gdp_ch * (m.gdp_conv_kernel - 1) * sizeof(float), s);
    }
    if (gdp_ssm_state_) {
        cudaMemsetAsync(gdp_ssm_state_, 0,
                        static_cast<size_t>(m.n_gdp) * m.gdp_n_v_heads * m.gdp_v_head_dim * m.gdp_qk_head_dim *
                            sizeof(float),
                        s);
    }
    mtp_h_carry_valid_ = false;
    last_win_pos_ = -1;
    if (shared_owner_ != nullptr && shared_owner_->gdp_ssm_win_owner_ == this) {
        shared_owner_->gdp_ssm_win_owner_ = nullptr;
    }
}

void NemochonkSession::reset() {
    for (auto& a : dsa_kv_arrays_) a.trim(0);
    for (auto& a : dsa_idx_k_arrays_) a.trim(0);
    for (auto& a : dsa_kv_host_arrays_) {
        if (a) a->trim(0);
    }
    if (model_.mtp_enabled()) {
        mtp_kv_array_.trim(0);
        mtp_kv_host_array_.trim(0);
        mtp_idx_k_array_.trim(0);
    }
    if (kv_on_host_) {
        kv_on_host_ = false;
        invalidate_kv_graphs();
    }
    dflash2_pending_T_ = 0;
    draft_n_ = 0;
    dflash2_stored_ = false;
    release_prefill_staging();
}


}  // namespace moengine::models::nemochonk
