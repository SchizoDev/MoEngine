// src/models/inkling2/session_spec.cpp - InklingSession DSpark speculative drafting (mtp.safetensors).
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2DSparkModel / Inkling2DSparkSpeculator.
#include "models/inkling2/session_internal.hpp"
#include "moengine/core/diag.hpp"
#include "moengine/models/inkling2/dspark_kernels.hpp"

namespace moengine::models::inkling2 {

void InklingSession::dspark_commit_taps(int row0, int count, int64_t pos0) {
    if (!model_.dspark_enabled() || count <= 0 || !d_dspark_taps_[0]) return;
    const DsparkWeights& ds = model_.dspark();
    const int H = ds.hidden_size;
    const int kv_size = ds.num_kv_heads * ds.head_dim;
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);

    // Ensure draft full-attention KV ElasticArrays cover up to pos0 + count.
    if (ds.n_full_layers > 0) {
        const uint64_t need_b = static_cast<uint64_t>(pos0 + count) * static_cast<uint64_t>(kv_size) * 2ull;
        const uint64_t reserve = model_.vram_reserve();
        std::string err;
        for (int fi = 0; fi < ds.n_full_layers; ++fi) {
            for (core::ElasticArray* arr : {dspark_full_k_[static_cast<size_t>(fi)].get(),
                                            dspark_full_v_[static_cast<size_t>(fi)].get()}) {
                if (arr && arr->backed() < need_b) {
                    if (!arr->ensure(need_b, reserve, err, stream_)) {
                        model_.lend_vram_for_kv(arr->growth(need_b) + (32ull << 20), /*allow_below_min=*/true);
                        err.clear();
                        if (!arr->ensure(need_b, reserve, err, stream_)) {
                            cuda_err_ = "inkling2 dspark: draft full KV grow failed: " + err;
                            return;
                        }
                    }
                }
            }
        }
    }

    // Process in chunks of kDsparkCtxChunk (256) so prefill commits use minimal scratch.
    for (int off = 0; off < count; off += kDsparkCtxChunk) {
        const int tn = std::min(kDsparkCtxChunk, count - off);
        const int r_base = row0 + off;
        const uint16_t* t0 = d_dspark_taps_[0] + static_cast<size_t>(r_base) * H;
        const uint16_t* t1 = d_dspark_taps_[1] + static_cast<size_t>(r_base) * H;
        const uint16_t* t2 = d_dspark_taps_[2] + static_cast<size_t>(r_base) * H;
        const uint16_t* t3 = d_dspark_taps_[3] + static_cast<size_t>(r_base) * H;

        // Upload positions [pos0 + off .. pos0 + off + tn - 1] via pinned host buffer.
        for (int i = 0; i < tn; ++i) h_dspark_ctx_pos_[i] = static_cast<int32_t>(pos0 + off + i);
        cudaMemcpyAsync(d_dspark_ctx_pos_, h_dspark_ctx_pos_, static_cast<size_t>(tn) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, cu);

        int loc_idx = 0;
        int full_idx = 0;
        for (int l = 0; l < ds.num_layers; ++l) {
            const DsparkLayerWeights& dl = ds.layers[static_cast<size_t>(l)];
            kernels::dspark_mix_rmsnorm(t0, t1, t2, t3, ds.fuse_alpha + static_cast<size_t>(l) * 4,
                                        dl.dflare_norm, tn, H, ds.rms_norm_eps,
                                        nullptr, d_dspark_ctx_h_, stream_);
            bf16_linear(d_dspark_ctx_h_, dl.kv_proj_ctx, d_dspark_kv_ctx_, tn);

            uint16_t* kc = nullptr;
            uint16_t* vc = nullptr;
            int64_t cap = 0;
            if (dl.is_local) {
                kc = dspark_swa_k_[static_cast<size_t>(loc_idx)];
                vc = dspark_swa_v_[static_cast<size_t>(loc_idx)];
                cap = dspark_swa_ring_size_;
                ++loc_idx;
            } else {
                kc = reinterpret_cast<uint16_t*>(dspark_full_k_[static_cast<size_t>(full_idx)]->data());
                vc = reinterpret_cast<uint16_t*>(dspark_full_v_[static_cast<size_t>(full_idx)]->data());
                cap = max_ctx_;
                ++full_idx;
            }
            kernels::dspark_ctx_kv_store(d_dspark_kv_ctx_, d_dspark_ctx_pos_, dl.k_norm_ctx,
                                         kc, vc, cap, dl.is_local, tn, ds.num_kv_heads, ds.head_dim,
                                         ds.rms_norm_eps, ds.rope_theta, stream_);
        }
        // Guard pinned host buffer h_dspark_ctx_pos_ before next loop iteration overwrites it.
        if (off + tn < count) {
            cudaEventRecord(static_cast<cudaEvent_t>(d2h_ev_), cu);
            cudaEventSynchronize(static_cast<cudaEvent_t>(d2h_ev_));  // sync-ok: reuse pinned pos buffer across prefill subchunks
        }
    }

    // Compute Markov head f_rnn from the last committed token (row0 + count - 1).
    const int last_r = row0 + count - 1;
    kernels::dspark_mix_rmsnorm(d_dspark_taps_[0] + static_cast<size_t>(last_r) * H,
                                d_dspark_taps_[1] + static_cast<size_t>(last_r) * H,
                                d_dspark_taps_[2] + static_cast<size_t>(last_r) * H,
                                d_dspark_taps_[3] + static_cast<size_t>(last_r) * H,
                                ds.fuse_alpha + static_cast<size_t>(ds.num_layers) * 4,
                                ds.markov_dflare_norm, 1, H, ds.rms_norm_eps,
                                nullptr, d_dspark_frnn_, stream_);
    dspark_ctx_len_ = pos0 + count;
    dspark_have_frnn_ = true;
}

model::Result InklingSession::decode_kept(ModelSession* const* sessions, const int* kept, int n) {
    if (!model_.dspark_enabled()) return {};
    for (int i = 0; i < n; ++i) {
        auto* s = static_cast<InklingSession*>(sessions[i]);
        if (!s) continue;
        const int keep = std::min(std::max(0, kept[i]), s->win_T_);
        if (keep > 0 && s->win_taps_valid_) {
            s->dspark_commit_taps(s->win_row0_, keep, s->win_pos_);
            if (!s->cuda_err_.empty()) {
                return {model::Status::Error, s->cuda_err_};
            }
            if (n > 1) {
                // sync-ok: serialize shared DSpark context-staging scratch across multi-slot batch sessions
                if (cudaStreamSynchronize(static_cast<cudaStream_t>(s->stream_)) != cudaSuccess) {
                    return {model::Status::Error, "inkling2 dspark: decode_kept sync failed"};
                }
            }
        }
        s->win_taps_valid_ = false;
    }
    return {};
}

void InklingSession::launch_draft_body(int W, int Q) {
    const DsparkWeights& ds = model_.dspark();
    const int H = ds.hidden_size;
    const int F = ds.intermediate_size;
    const int R = ds.markov_rank;
    const int V = model_.meta().unpadded_vocab_size;
    const float eps = ds.rms_norm_eps;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(ds.head_dim));
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);

    // 1. Embed draft block [anchor, mask x (W-1)] -> d_dspark_res_ (BF16) and d_dspark_h_ (FP32).
    kernels::dspark_embed_block(model_.embed_tokens_dev(), model_.embed_norm(), ds.mask_embed,
                                d_dspark_prev_tok_, W, H, V, eps, d_dspark_res_, d_dspark_h_, stream_);

    // 2. Run 3 dense DSpark transformer layers over bidirectional block + context KV.
    int loc_idx = 0;
    int full_idx = 0;
    for (int l = 0; l < ds.num_layers; ++l) {
        const DsparkLayerWeights& dl = ds.layers[static_cast<size_t>(l)];
        if (l == 0) {
            kernels::dspark_add_rmsnorm(d_dspark_h_, nullptr, dl.input_norm, W, H, eps,
                                        nullptr, d_dspark_h_, stream_);
        } else {
            kernels::dspark_add_rmsnorm(d_dspark_h_, d_dspark_res_, dl.input_norm, W, H, eps,
                                        nullptr, d_dspark_h_, stream_);
        }

        bf16_linear_tc(d_dspark_h_, dl.qkv_proj, d_dspark_qkv_, W);
        kernels::dspark_qk_norm_rope(d_dspark_qkv_, d_dspark_pos0_, dl.q_norm, dl.k_norm,
                                     W, ds.num_heads, ds.num_kv_heads, ds.head_dim,
                                     eps, ds.rope_theta, d_dspark_q_, d_dspark_k_, d_dspark_v_, stream_);

        const uint16_t* kc = nullptr;
        const uint16_t* vc = nullptr;
        int64_t cap = 0;
        if (dl.is_local) {
            kc = dspark_swa_k_[static_cast<size_t>(loc_idx)];
            vc = dspark_swa_v_[static_cast<size_t>(loc_idx)];
            cap = dspark_swa_ring_size_;
            ++loc_idx;
        } else {
            kc = reinterpret_cast<const uint16_t*>(dspark_full_k_[static_cast<size_t>(full_idx)]->data());
            vc = reinterpret_cast<const uint16_t*>(dspark_full_v_[static_cast<size_t>(full_idx)]->data());
            cap = max_ctx_;
            ++full_idx;
        }
        kernels::dspark_block_attn(d_dspark_q_, d_dspark_k_, d_dspark_v_, kc, vc,
                                   d_dspark_pos0_, dl.is_local ? ds.sliding_window : 0, cap, dl.is_local,
                                   W, ds.num_heads, ds.num_kv_heads, ds.head_dim, attn_scale,
                                   d_dspark_attn_, stream_);

        bf16_linear_tc(d_dspark_attn_, dl.o_proj, d_dspark_h_, W);
        kernels::dspark_add_rmsnorm(d_dspark_h_, d_dspark_res_, dl.post_attn_norm, W, H, eps,
                                    nullptr, d_dspark_h_, stream_);

        bf16_linear_tc(d_dspark_h_, dl.gate_up_proj, d_dspark_mlp_gu_, W);
        kernels::dspark_silu_mul(d_dspark_mlp_gu_, W, F, d_dspark_mlp_h_, stream_);
        bf16_linear_tc(d_dspark_mlp_h_, dl.down_proj, d_dspark_h_, W);
    }

    // 3. Final fused add + RMSNorm -> d_dspark_h_ [W, H].
    kernels::dspark_add_rmsnorm(d_dspark_h_, d_dspark_res_, ds.final_norm, W, H, eps,
                                nullptr, d_dspark_h_, stream_);

    // 4. Fill-in layout: rows 1..Q predict the Q draft tokens.
    const float* draft_hidden = d_dspark_h_ + static_cast<size_t>(H);  // row 1..Q
    bf16_linear_tc(draft_hidden, model_.lm_head(), d_dspark_logits_, Q);

    // Precompute Markov RNN context terms for all Q steps at once.
    kernels::dspark_rnn_ctx_concat(draft_hidden, d_dspark_frnn_, Q, H, d_dspark_rnn_cat_, stream_);
    bf16_linear_tc(d_dspark_rnn_cat_, ds.rnn_w_ctx, d_dspark_rnn_ctx_, Q);
    kernels::dspark_add_bias_f32(d_dspark_rnn_ctx_, ds.rnn_bias, Q, 3 * R, stream_);

    // 5. Sequential Markov RNN chain (zero host syncs inside loop).
    cudaMemsetAsync(d_dspark_state_[0], 0, static_cast<size_t>(R) * sizeof(uint16_t), cu);
    const float softcap = model_.meta().final_logit_softcapping;
    for (int i = 0; i < Q; ++i) {
        const uint16_t* st_in = d_dspark_state_[i & 1];
        uint16_t* st_out = d_dspark_state_[(i + 1) & 1];
        const int32_t* prev_ptr = (i == 0) ? d_dspark_prev_tok_ : (d_dspark_drafts_ + (i - 1));
        kernels::dspark_markov_step_gate(st_in, ds.markov_w1_dev, prev_ptr, ds.rnn_w_st,
                                         d_dspark_rnn_ctx_ + static_cast<size_t>(i) * (3 * R),
                                         R, V, st_out, d_dspark_latent_, stream_);
        kernels::dspark_markov_bias_softcap_argmax(
            d_dspark_logits_ + static_cast<size_t>(i) * V, d_dspark_latent_,
            ds.fold_weight, ds.fold_bias, V, R, softcap,
            d_dspark_blk_val_, d_dspark_blk_idx_, d_dspark_blk_sum_,
            d_dspark_drafts_ + i, d_dspark_confs_ + i, stream_);
    }
}

model::Result InklingSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    n_drafts_ = 0;
    draft_cached_ = false;
    if (!model_.dspark_enabled()) {
        return {model::Status::NotImplemented, "inkling2: DSpark drafter is not loaded"};
    }
    const DsparkWeights& ds = model_.dspark();
    const int W = ds.block_size;
    const int max_d = std::min(ds.num_drafts, model_.spec_window() - 1);
    const int Q = (n <= 0) ? max_d : std::min(max_d, n);
    if (Q <= 0 || W < 2 || pos < 0 || pos + W > max_ctx_) return {};

    // Auto-flush pending window taps if decode_kept was not invoked after prompt-tail decode_window.
    if (win_taps_valid_ && dspark_ctx_len_ < pos && win_pos_ == dspark_ctx_len_) {
        const int pending = static_cast<int>(pos - win_pos_);
        if (pending > 0 && pending <= win_T_) {
            dspark_commit_taps(win_row0_, pending, win_pos_);
            if (!cuda_err_.empty()) return {model::Status::Error, cuda_err_};
            win_taps_valid_ = false;
        }
    }
    if (!dspark_have_frnn_ || dspark_ctx_len_ != pos) {
        return {};
    }

    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    *h_dspark_prev_tok_ = anchor;
    *h_dspark_pos0_ = pos;
    cudaMemcpyAsync(d_dspark_prev_tok_, h_dspark_prev_tok_, sizeof(int32_t), cudaMemcpyHostToDevice, cu);
    cudaMemcpyAsync(d_dspark_pos0_, h_dspark_pos0_, sizeof(int64_t), cudaMemcpyHostToDevice, cu);

    cuda_err_.clear();
    const bool can_graph = !moengine::core::diagnostics().profile;
    if (!can_graph) {
        launch_draft_body(W, Q);
    } else {
        model::GraphLru<core::CapturedGraph>::Key gkey = {static_cast<uint64_t>(W), static_cast<uint64_t>(Q)};
        std::string gerr;
        if (core::CapturedGraph* g = draft_graphs_.find(gkey)) {
            if (!g->launch(stream_, gerr)) {
                return {model::Status::Error, "inkling2 dspark: draft graph launch failed: " + gerr};
            }
        } else if (uint8_t* seen = draft_seen_.find(gkey); seen == nullptr) {
            draft_seen_.insert(std::move(gkey), uint8_t(model::BatchShared::kSeenOnce));
            launch_draft_body(W, Q);
        } else if (*seen == model::BatchShared::kGraphless ||
                   model::batch_capture_held().load(std::memory_order_relaxed)) {
            launch_draft_body(W, Q);
        } else {
            launch_draft_body(W, Q);
            if (!cuda_err_.empty()) return {model::Status::Error, cuda_err_};
            core::CapturedGraph fresh;
            if (!fresh.begin(stream_, gerr)) {
                return {model::Status::Error, "inkling2 dspark: draft graph begin failed: " + gerr};
            }
            launch_draft_body(W, Q);
            if (!cuda_err_.empty()) {
                cudaGraph_t dropped = nullptr;
                cudaStreamEndCapture(cu, &dropped);
                if (dropped) cudaGraphDestroy(dropped);
                (void) cudaGetLastError();
                return {model::Status::Error, cuda_err_};
            }
            if (!fresh.end(stream_, gerr)) {
                if (fresh.status() == cudaErrorMemoryAllocation) {
                    (void) cudaGetLastError();
                    *seen = model::BatchShared::kGraphless;
                } else {
                    return {model::Status::Error, "inkling2 dspark: draft graph end failed: " + gerr};
                }
            } else {
                draft_graphs_.insert(std::move(gkey), std::move(fresh));
            }
        }
    }
    if (!cuda_err_.empty()) return {model::Status::Error, cuda_err_};

    // Launch hook runs host commit/emit in the shadow of the DSpark GPU stream!
    if (draft_launch_hook_ && *draft_launch_hook_) {
        (*draft_launch_hook_)();
    }
    n_drafts_ = Q;
    return {};
}

model::Result InklingSession::draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos,
                                          const int* n, int count) {
    if (!model_.dspark_enabled()) {
        return {model::Status::NotImplemented, "inkling2: DSpark drafter is not loaded"};
    }
    if (count <= 0) return {};
    if (count == 1) {
        return peers[0]->draft_begin(anchors[0], pos[0], n[0]);
    }
    // Serialize multi-slot drafting so sessions never race on shared DSpark scratch buffers;
    // cache each slot's drafted IDs and calibrated probabilities on host so draft_end() is race-free.
    for (int i = 0; i < count; ++i) {
        auto* s = static_cast<InklingSession*>(peers[i]);
        if (!s) continue;
        model::Result r = s->draft_begin(anchors[i], pos[i], n[i]);
        if (!r.ok()) return r;
        if (s->n_drafts_ > 0) {
            const int take = std::min(s->n_drafts_, 16);
            cudaStream_t cu = static_cast<cudaStream_t>(s->stream_);
            if (cudaMemcpyAsync(s->h_draft_cache_, s->d_dspark_drafts_, static_cast<size_t>(take) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
                cudaMemcpyAsync(s->h_draft_conf_cache_, s->d_dspark_confs_, static_cast<size_t>(take) * sizeof(float),
                                cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
                cudaStreamSynchronize(cu) != cudaSuccess) {  // sync-ok: isolate shared DSpark scratch between batch slots
                return {model::Status::Error, "inkling2 dspark: draft_batch D2H failed"};
            }
            s->n_drafts_ = take;
            s->draft_cached_ = true;
        }
    }
    return {};
}

model::Result InklingSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    n = 0;
    if (!model_.dspark_enabled() || n_drafts_ <= 0) return {};
    const int take = std::min(n_drafts_, max_n);
    if (take <= 0) return {};
    if (draft_cached_) {
        std::memcpy(ids, h_draft_cache_, static_cast<size_t>(take) * sizeof(int32_t));
        std::memcpy(conf, h_draft_conf_cache_, static_cast<size_t>(take) * sizeof(float));
        draft_cached_ = false;
    } else {
        cudaStream_t cu = static_cast<cudaStream_t>(stream_);
        if (cudaMemcpyAsync(ids, d_dspark_drafts_, static_cast<size_t>(take) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
            cudaMemcpyAsync(conf, d_dspark_confs_, static_cast<size_t>(take) * sizeof(float),
                            cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
            cudaStreamSynchronize(cu) != cudaSuccess) {  // sync-ok: return drafted token IDs and confidences to serve loop
            return {model::Status::Error, "inkling2 dspark: draft_end D2H failed"};
        }
    }
    n = take;
    (void) need;
    return {};
}

}  // namespace moengine::models::inkling2
