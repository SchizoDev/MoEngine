// src/models/inkling2/session_forward.cpp - InklingSession 48-visit looped forward, sampling, and BatchSession hooks.
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2LoopModel.
#include "models/inkling2/session_internal.hpp"
#include "moengine/core/diag.hpp"
#include "moengine/core/progress.hpp"

namespace moengine::models::inkling2 {
namespace {

inline void check_cu(cudaError_t e, const char* what, std::string& err) {
    if (e != cudaSuccess && err.empty()) {
        err = std::string("inkling2: ") + what + " failed: " + cudaGetErrorString(e);
    }
}

inline void check_cb(cublasStatus_t st, const char* what, std::string& err) {
    if (st != CUBLAS_STATUS_SUCCESS && err.empty()) {
        err = std::string("inkling2: ") + what + " failed (cublasStatus=" + std::to_string(static_cast<int>(st)) + ")";
    }
}

inline int splits_launch_bucket(int max_n_keys) {
    if (max_n_keys <= 256) return 1;
    if (max_n_keys <= 1024) return 8;
    if (max_n_keys <= 2048) return 16;
    if (max_n_keys <= 4096) return 32;
    return 64;
}

}  // namespace

model::Result InklingSession::stage_forward_inputs(const std::vector<SegSpec>& segs, int total_T,
                                                   int& out_max_splits) {
    if (!ensure_shared_scratch(total_T)) {
        return {model::Status::Refused,
                "inkling2: out of VRAM for forward scratch (T=" + std::to_string(total_T) + ")"};
    }

    cuda_err_.clear();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);

    // Reset forward-only SConv rings whenever a fresh conversation begins at pos == 0.
    int max_n_keys = 0;
    for (const auto& s : segs) {
        if (s.pos == 0) s.session->reset_conv_rings();
        max_n_keys = std::max(max_n_keys, static_cast<int>(s.pos + s.n_tokens));
    }
    out_max_splits = splits_launch_bucket(max_n_keys);

    // Stage tokens (or precomputed vision embeddings) & positions on host -> H2D.
    const bool use_embeds = (segs.size() == 1 && segs[0].emb_rows != nullptr);
    int cur_row = 0;
    for (const auto& s : segs) {
        for (int i = 0; i < s.n_tokens; ++i) {
            h_tokens_[cur_row + i] = s.tokens ? s.tokens[i] : 0;
            h_pos_[cur_row + i] = static_cast<int32_t>(s.pos + i);
        }
        cur_row += s.n_tokens;
    }
    if (use_embeds) {
        const size_t emb_bytes =
            static_cast<size_t>(total_T) * static_cast<size_t>(model_.meta().hidden_size) * sizeof(float);
        check_cu(cudaMemcpyAsync(d_proj_out_, segs[0].emb_rows, emb_bytes, cudaMemcpyHostToDevice, cu),
                 "vision embeds H2D", cuda_err_);
    } else {
        check_cu(cudaMemcpyAsync(d_tokens_, h_tokens_, static_cast<size_t>(total_T) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, cu),
                 "tokens H2D", cuda_err_);
    }
    check_cu(cudaMemcpyAsync(d_pos_, h_pos_, static_cast<size_t>(total_T) * sizeof(int32_t),
                             cudaMemcpyHostToDevice, cu),
             "pos H2D", cuda_err_);

    model_.sync_expert_tables(stream_);
    if (!cuda_err_.empty()) {
        return {model::Status::Error, cuda_err_};
    }
    return {};
}

void InklingSession::launch_forward_body(const std::vector<SegSpec>& segs, int total_T, int max_splits_launch,
                                         bool compute_logits, int head_row0, int head_n, bool is_prefill) {
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    const Inkling2Meta& m = model_.meta();
    const int H = m.hidden_size;
    const int n_heads = m.num_attention_heads;
    const int n_kv = m.num_key_value_heads;
    const int hd = m.head_dim;
    const int d_rel = m.d_rel;
    const int q_dim = n_heads * hd;
    const int kv_dim = n_kv * hd;
    const int q_side = q_dim + n_heads * d_rel + q_dim + n_heads;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    // 1. Token embedding + embed_norm -> stack[0] (BF16); vision embeddings bypass embed_norm (exact vLLM model.py).
    if (segs.size() == 1 && segs[0].emb_rows != nullptr) {
        kernels::f32_to_bf16(d_proj_out_, d_stack_bf16_[0], static_cast<int64_t>(total_T) * H, stream_);
    } else {
        kernels::embed_norm_bf16(model_.embed_tokens_dev(), d_tokens_, model_.embed_norm(),
                                 total_T, H, m.unpadded_vocab_size, m.rms_norm_eps,
                                 d_stack_bf16_[0], nullptr, stream_);
    }

    const auto& layers = model_.layers();
    const bool capture_taps = model_.dspark_enabled() && (d_dspark_taps_[0] != nullptr);
    int tap_visits[3] = {-1, -1, -1};
    if (capture_taps) {
        const auto& tids = model_.dspark().target_layer_ids;
        for (int ti = 0; ti < 3 && ti < static_cast<int>(tids.size()); ++ti) {
            tap_visits[ti] = tids[static_cast<size_t>(ti)];
        }
    }
    bool have_prelude_dest = false;
    int prelude_blocks = 0;

    // 2. Walk all 48 visits (6 prelude + 3x12 core + 6 coda), faithful to vLLM Inkling2LoopModel.forward().
    for (const WalkStep& step : m.walk) {
        const LoopVisit& vis = m.visits[static_cast<size_t>(step.visit_idx)];
        const LayerWeights& lw = layers[static_cast<size_t>(step.layer)];
        const int nb = step.num_blocks_before;

        // Handle loop core prelude save / pass restart.
        if (step.save_prelude) {
            prelude_blocks = nb;
            check_cu(cudaMemcpyAsync(d_prelude_bf16_, d_stack_bf16_[nb],
                                     static_cast<size_t>(total_T) * H * sizeof(uint16_t),
                                     cudaMemcpyDeviceToDevice, cu),
                     "save prelude_partial", cuda_err_);
        } else if (step.restart_loop) {
            // Message bank = previous pass's blocks after prelude (stack[prelude_blocks + 1], stack[prelude_blocks + 2]).
            check_cu(cudaMemcpyAsync(d_bank_bf16_[0], d_stack_bf16_[prelude_blocks + 1],
                                     static_cast<size_t>(total_T) * H * sizeof(uint16_t),
                                     cudaMemcpyDeviceToDevice, cu),
                     "save bank[0]", cuda_err_);
            check_cu(cudaMemcpyAsync(d_bank_bf16_[1], d_stack_bf16_[prelude_blocks + 2],
                                     static_cast<size_t>(total_T) * H * sizeof(uint16_t),
                                     cudaMemcpyDeviceToDevice, cu),
                     "save bank[1]", cuda_err_);
            // Restart from prelude state.
            check_cu(cudaMemcpyAsync(d_stack_bf16_[prelude_blocks], d_prelude_bf16_,
                                     static_cast<size_t>(total_T) * H * sizeof(uint16_t),
                                     cudaMemcpyDeviceToDevice, cu),
                     "restore prelude_partial", cuda_err_);
            if (!have_prelude_dest) {
                const uint16_t* st_ptrs[8];
                for (int b = 0; b < prelude_blocks; ++b) st_ptrs[b] = d_stack_bf16_[b];
                const int n_q = lw.is_local ? 1 : 3;
                kernels::attn_res_mix(st_ptrs, prelude_blocks, d_prelude_bf16_, nullptr,
                                      lw.attn_res_query, n_q, nullptr, total_T, H,
                                      1e-6f, m.rms_norm_eps, nullptr, d_prelude_dest_f32_, stream_);
                have_prelude_dest = true;
            }
        }

        // Capture DSpark target hidden taps before visits [5, 23, 41] (exact vLLM Inkling2LoopModel.forward).
        if (capture_taps) {
            for (int ti = 0; ti < 3; ++ti) {
                if (step.visit_idx == tap_visits[ti]) {
                    check_cu(cudaMemcpyAsync(d_dspark_taps_[ti], d_stack_bf16_[nb],
                                             static_cast<size_t>(total_T) * H * sizeof(uint16_t),
                                             cudaMemcpyDeviceToDevice, cu),
                             "dspark tap capture", cuda_err_);
                }
            }
        }

        // Build per-segment cache & SConv ring pointer table for this visit.
        kernels::SegPointers sp;
        sp.n_segs = static_cast<int>(segs.size());
        int r0 = 0;
        for (int si = 0; si < sp.n_segs; ++si) {
            InklingSession* ss = segs[static_cast<size_t>(si)].session;
            sp.row0[si] = r0;
            sp.row_end[si] = r0 + segs[static_cast<size_t>(si)].n_tokens;
            r0 = sp.row_end[si];
            if (vis.is_local) {
                sp.k_cache[si] = ss->swa_k_[static_cast<size_t>(vis.swa_slot)];
                sp.v_cache[si] = ss->swa_v_[static_cast<size_t>(vis.swa_slot)];
            } else {
                sp.k_cache[si] = ss->full_k_[static_cast<size_t>(vis.full_slot)]->data();
                sp.v_cache[si] = ss->full_v_[static_cast<size_t>(vis.full_slot)]->data();
            }
            sp.k_ring[si] = ss->k_rings_[static_cast<size_t>(vis.slot)];
            sp.v_ring[si] = ss->v_rings_[static_cast<size_t>(vis.slot)];
            sp.a_ring[si] = ss->a_rings_[static_cast<size_t>(vis.slot)];
            sp.m_ring[si] = ss->m_rings_[static_cast<size_t>(vis.slot)];
        }

        // 2a. Compute attention inputs (x_q, x_k, x_v).
        const float* x_q = nullptr;
        const float* x_k = nullptr;
        const float* x_v = nullptr;
        if (step.has_messages) {
            // Compute 4-stream loop messages from bank[0..1] (exact vLLM Inkling2LoopModel).
            const uint16_t* b0_ptr[1] = {d_bank_bf16_[0]};
            kernels::attn_res_mix(b0_ptr, 1, d_bank_bf16_[1], nullptr, lw.msg_queries, 4,
                                  nullptr, total_T, H, 1e-6f, m.rms_norm_eps, nullptr, d_messages_f32_, stream_);
            const float* dest_attn = nullptr;
            if (step.restart_loop) {
                dest_attn = d_prelude_dest_f32_;
            } else {
                const uint16_t* st_ptrs[8];
                for (int b = 0; b < nb; ++b) st_ptrs[b] = d_stack_bf16_[b];
                const int n_q = lw.is_local ? 1 : 3;
                kernels::attn_res_mix(st_ptrs, nb, d_stack_bf16_[nb], nullptr, lw.attn_res_query, n_q,
                                      nullptr, total_T, H, 1e-6f, m.rms_norm_eps, nullptr, d_sub_in_f32_, stream_);
                dest_attn = d_sub_in_f32_;
            }
            // Blend streams 0..2 (attn/q, k, v). Local layers broadcast dest & attn_norm across the 3 streams.
            kernels::ctrl_pair_rms_norm(dest_attn, lw.is_local, d_messages_f32_, 3, total_T, H, 1e-6f,
                                        nullptr, d_ctrl_pair_f32_, stream_);
            for (int cs = 0; cs < 3; ++cs) {
                const float* pair_s = d_ctrl_pair_f32_ + static_cast<size_t>(cs) * total_T * (2 * H);
                float* hid_s = d_ctrl_hid_f32_ + static_cast<size_t>(cs) * total_T * m.gate_rank;
                float* gf_s = d_ctrl_gf_f32_ + static_cast<size_t>(cs) * total_T * (2 * H);
                bf16_linear(pair_s, lw.ctrl_down[cs], hid_s, total_T);
                kernels::round_bf16_inplace_f32(hid_s, static_cast<int64_t>(total_T) * m.gate_rank, stream_);
                bf16_linear(hid_s, lw.ctrl_gf[cs], gf_s, total_T);
            }
            kernels::ctrl_blend_rms_norm(dest_attn, lw.is_local, d_messages_f32_, d_ctrl_gf_f32_,
                                         lw.attn_norm, lw.is_local, 3, total_T, H, m.rms_norm_eps,
                                         d_sub_in_bf16_, d_sub_in_f32_, stream_);
            x_q = d_sub_in_f32_;
            x_k = d_sub_in_f32_ + static_cast<size_t>(total_T) * H;
            x_v = d_sub_in_f32_ + 2ull * static_cast<size_t>(total_T) * H;
        } else if (nb == 0) {
            const int n_in = lw.is_local ? 1 : 3;
            for (int j = 0; j < n_in; ++j) {
                kernels::rms_norm_bf16(d_stack_bf16_[0], lw.attn_norm + static_cast<size_t>(j) * H,
                                       total_T, H, m.rms_norm_eps,
                                       d_sub_in_bf16_ + static_cast<size_t>(j) * total_T * H,
                                       d_sub_in_f32_ + static_cast<size_t>(j) * total_T * H, stream_);
            }
            x_q = d_sub_in_f32_;
            x_k = lw.is_local ? x_q : (d_sub_in_f32_ + static_cast<size_t>(total_T) * H);
            x_v = lw.is_local ? x_q : (d_sub_in_f32_ + 2ull * static_cast<size_t>(total_T) * H);
        } else {
            const uint16_t* st_ptrs[8];
            for (int b = 0; b < nb; ++b) st_ptrs[b] = d_stack_bf16_[b];
            const int n_q = lw.is_local ? 1 : 3;
            kernels::attn_res_mix(st_ptrs, nb, d_stack_bf16_[nb], nullptr, lw.attn_res_query, n_q,
                                  lw.attn_norm, total_T, H, 1e-6f, m.rms_norm_eps,
                                  d_sub_in_bf16_, d_sub_in_f32_, stream_);
            x_q = d_sub_in_f32_;
            x_k = lw.is_local ? x_q : (d_sub_in_f32_ + static_cast<size_t>(total_T) * H);
            x_v = lw.is_local ? x_q : (d_sub_in_f32_ + 2ull * static_cast<size_t>(total_T) * H);
        }

        // 2b. Attention projections (verbatim BF16). Fuse QKV on local layers when x_q == x_k == x_v.
        const bool fuse_qkv = lw.is_local && (x_k == x_q) && (x_v == x_q) && (lw.qkv_proj.data != nullptr);
        int ldq = q_side;
        const float* yk_ptr = d_yk_;
        const float* yv_ptr = d_yv_;
        int ldk = kv_dim;
        int ldv = kv_dim;
        if (fuse_qkv) {
            bf16_linear(x_q, lw.qkv_proj, d_yq_, total_T);
            ldq = q_side + 2 * kv_dim;
            yk_ptr = d_yq_ + q_side;
            yv_ptr = d_yq_ + q_side + kv_dim;
            ldk = ldq;
            ldv = ldq;
        } else {
            bf16_linear(x_q, lw.q_side_proj, d_yq_, total_T);
            bf16_linear(x_k, lw.k_proj, d_yk_, total_T);
            bf16_linear(x_v, lw.v_proj, d_yv_, total_T);
            if (!lw.is_local) {
                bf16_linear(x_k, lw.k_sconv_proj, d_k_dyn_, total_T);
                bf16_linear(x_v, lw.v_sconv_proj, d_v_dyn_, total_T);
            }
        }

        // On local-layer prefill chunks (T > kMaxBatchRows), stage into shared transient SWA ring of size
        // (sliding_window_size + T) so persistent per-slot SWA rings stay compact (sliding_window_size + kMaxBatchRows).
        const bool stage_swa_prefill =
            is_prefill && vis.is_local && sp.n_segs == 1 && total_T > kMaxBatchRows &&
            d_prefill_swa_k_ != nullptr && d_prefill_swa_v_ != nullptr;
        const int64_t visit_kv_cap =
            vis.is_local ? (stage_swa_prefill ? static_cast<int64_t>(m.sliding_window_size + total_T) : swa_ring_size_)
                         : max_ctx_;
        void* orig_swa_k = sp.k_cache[0];
        void* orig_swa_v = sp.v_cache[0];
        if (stage_swa_prefill) {
            const int64_t pos0 = segs[0].pos;
            const int prev_len = static_cast<int>(std::min<int64_t>(pos0, m.sliding_window_size));
            if (prev_len > 0) {
                kernels::copy_swa_ring(orig_swa_k, swa_ring_size_, d_prefill_swa_k_, visit_kv_cap,
                                       pos0 - prev_len, prev_len, kv_dim, model_.kv_format(), stream_);
                kernels::copy_swa_ring(orig_swa_v, swa_ring_size_, d_prefill_swa_v_, visit_kv_cap,
                                       pos0 - prev_len, prev_len, kv_dim, model_.kv_format(), stream_);
            }
            sp.k_cache[0] = d_prefill_swa_k_;
            sp.v_cache[0] = d_prefill_swa_v_;
        }

        // 2c. Attention prologue (SConv + K clip + V norm -> KV cache + Q/R clip + tau) & relative bias.
        kernels::AttnPrepareArgs pa;
        pa.yq = d_yq_;
        pa.ldq = ldq;
        pa.yk = yk_ptr;
        pa.ldk = ldk;
        pa.yv = yv_ptr;
        pa.ldv = ldv;
        pa.k_dyn = lw.is_local ? nullptr : d_k_dyn_;
        pa.v_dyn = lw.is_local ? nullptr : d_v_dyn_;
        pa.k_conv = lw.k_conv;
        pa.v_conv = lw.v_conv;
        pa.q_scale = lw.q_scale;
        pa.r_scale = lw.r_scale;
        pa.pos = d_pos_;
        pa.segs = sp;
        pa.kv_cap = visit_kv_cap;
        pa.is_local = lw.is_local;
        pa.kv_format = model_.kv_format();
        pa.H = n_heads;
        pa.H_kv = n_kv;
        pa.D = hd;
        pa.D_rel = d_rel;
        pa.qk_clip = m.qk_l2_clip_threshold;
        pa.rel_clip = m.rel_l2_clip_threshold;
        pa.rms_eps = m.rms_norm_eps;
        pa.log_n_floor = m.log_scaling_n_floor;
        pa.log_alpha = m.log_scaling_alpha;
        pa.q_out = d_q_prep_;
        pa.q_out_bf16 = d_q_prep_bf16_;
        pa.r_out = d_r_prep_;
        kernels::attn_prepare(pa, total_T, stream_);

        if (total_T > kMaxBatchRows) {
            // Prefill: [T*H, 16] x [16, 1024] via exact FP32 cuBLAS GEMM; attn_prefill_tc rounds rb[dist] to BF16 in
            // registers so we avoid a separate 200 MB/layer round_bf16_inplace pass.
            const float alpha = 1.0f, beta = 0.0f;
            auto cb = static_cast<cublasHandle_t>(cublas_);
            check_cb(cublasSetStream(cb, static_cast<cudaStream_t>(stream_)), "cublasSetStream(rel_bias)", cuda_err_);
            check_cb(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N,
                                 m.rel_extent, total_T * n_heads, d_rel, &alpha,
                                 lw.rel_proj_t, d_rel,
                                 d_r_prep_, d_rel,
                                 &beta, d_rel_bias_, m.rel_extent),
                     "cublasSgemm(rel_bias)", cuda_err_);
        } else {
            kernels::compute_rel_bias(d_r_prep_, lw.rel_proj_t, total_T, n_heads, d_rel, m.rel_extent,
                                      d_rel_bias_, stream_);
        }

        // 2d. Attention core + fused gate + sink.
        kernels::AttnRunArgs ra;
        ra.q_f32 = d_q_prep_;
        ra.q_bf16 = d_q_prep_bf16_;
        ra.rel_bias = d_rel_bias_;
        ra.yq = d_yq_;
        ra.ldq = ldq;
        ra.gate_off = q_dim + n_heads * d_rel;
        ra.sink_off = q_dim + n_heads * d_rel + q_dim;
        ra.pos = d_pos_;
        ra.segs = sp;
        ra.kv_cap = visit_kv_cap;
        ra.window_size = lw.is_local ? m.sliding_window_size : 0;
        ra.rel_extent = m.rel_extent;
        ra.kv_format = model_.kv_format();
        ra.H = n_heads;
        ra.H_kv = n_kv;
        ra.D = hd;
        ra.max_splits_launch = max_splits_launch;
        ra.scale = attn_scale;
        ra.scratch = d_attn_scratch_;
        ra.out_f32 = d_attn_raw_;
        ra.out_bf16 = nullptr;

        if (is_prefill && sp.n_segs == 1 && total_T > kMaxBatchRows) {
            kernels::attn_prefill_tc(ra, total_T, stream_);
        } else {
            kernels::attn_decode(ra, total_T, stream_);
        }

        if (stage_swa_prefill) {
            // Commit the last min(total_T, sliding_window_size) newly written rows back into persistent SWA ring.
            const int64_t pos_end = segs[0].pos + total_T;
            const int keep = std::min(total_T, m.sliding_window_size);
            kernels::copy_swa_ring(d_prefill_swa_k_, visit_kv_cap, orig_swa_k, swa_ring_size_,
                                   pos_end - keep, keep, kv_dim, model_.kv_format(), stream_);
            kernels::copy_swa_ring(d_prefill_swa_v_, visit_kv_cap, orig_swa_v, swa_ring_size_,
                                   pos_end - keep, keep, kv_dim, model_.kv_format(), stream_);
        }

        // 2e. Output projection + post-attention SConv -> d_attn_out_bf16_.
        bf16_linear(d_attn_raw_, lw.o_proj, d_proj_out_, total_T);
        kernels::post_sconv_residual(d_proj_out_, lw.attn_post_conv, d_pos_, sp, /*use_mlp_ring=*/false,
                                     nullptr, nullptr, total_T, H, d_attn_out_bf16_, stream_);

        // 2f. MLP input AttnRes mix (+ loop message stream 3 blend when pass > 0).
        const uint16_t* mlp_st[8];
        int mlp_n_stack = 0;
        const uint16_t* mlp_last = nullptr;
        const uint16_t* mlp_add = nullptr;
        if (step.is_block_start) {
            for (int b = 0; b <= nb; ++b) mlp_st[b] = d_stack_bf16_[b];
            mlp_n_stack = nb + 1;
            mlp_last = d_attn_out_bf16_;
            mlp_add = nullptr;
        } else {
            for (int b = 0; b < nb; ++b) mlp_st[b] = d_stack_bf16_[b];
            mlp_n_stack = nb;
            mlp_last = d_stack_bf16_[nb];
            mlp_add = d_attn_out_bf16_;
        }

        if (step.has_messages) {
            kernels::attn_res_mix(mlp_st, mlp_n_stack, mlp_last, mlp_add, lw.mlp_res_query, 1,
                                  nullptr, total_T, H, 1e-6f, m.rms_norm_eps, nullptr, d_sub_in_f32_, stream_);
            const float* msg3 = d_messages_f32_ + 3ull * static_cast<size_t>(total_T) * H;
            kernels::ctrl_pair_rms_norm(d_sub_in_f32_, false, msg3, 1, total_T, H, 1e-6f,
                                        nullptr, d_ctrl_pair_f32_, stream_);
            bf16_linear(d_ctrl_pair_f32_, lw.ctrl_down[3], d_ctrl_hid_f32_, total_T);
            kernels::round_bf16_inplace_f32(d_ctrl_hid_f32_, static_cast<int64_t>(total_T) * m.gate_rank, stream_);
            bf16_linear(d_ctrl_hid_f32_, lw.ctrl_gf[3], d_ctrl_gf_f32_, total_T);
            kernels::ctrl_blend_rms_norm(d_sub_in_f32_, false, msg3, d_ctrl_gf_f32_, lw.mlp_norm, false,
                                         1, total_T, H, m.rms_norm_eps, d_sub_in_bf16_, d_sub_in_f32_, stream_);
        } else {
            kernels::attn_res_mix(mlp_st, mlp_n_stack, mlp_last, mlp_add, lw.mlp_res_query, 1,
                                  lw.mlp_norm, total_T, H, 1e-6f, m.rms_norm_eps, d_sub_in_bf16_, d_sub_in_f32_, stream_);
        }

        // 2g. MoE + post-MLP SConv + residual block write.
        run_moe_layer(lw, d_sub_in_f32_, d_proj_out_, total_T, is_prefill);
        const uint16_t* residual = step.is_block_start ? nullptr : d_stack_bf16_[nb];
        uint16_t* dst_stack = d_stack_bf16_[step.num_blocks_after];
        kernels::post_sconv_residual(d_proj_out_, lw.mlp_post_conv, d_pos_, sp, /*use_mlp_ring=*/true,
                                     d_attn_out_bf16_, residual, total_T, H, dst_stack, stream_);
    }

    // 3. Final AttnRes mix + output norm + verbatim BF16 lm_head + softcap 30.0.
    const bool need_final_norm = (compute_logits && head_n > 0) || capture_taps;
    if (need_final_norm) {
        const int final_nb = m.walk.back().num_blocks_after;
        const uint16_t* final_st[8];
        for (int b = 0; b < final_nb; ++b) final_st[b] = d_stack_bf16_[b];
        kernels::attn_res_mix(final_st, final_nb, d_stack_bf16_[final_nb], nullptr,
                              model_.output_res_query(), 1, model_.output_norm(),
                              total_T, H, 1e-6f, m.rms_norm_eps, d_sub_in_bf16_, d_sub_in_f32_, stream_);
        if (capture_taps) {
            check_cu(cudaMemcpyAsync(d_dspark_taps_[3], d_sub_in_bf16_,
                                     static_cast<size_t>(total_T) * H * sizeof(uint16_t),
                                     cudaMemcpyDeviceToDevice, cu),
                     "dspark final tap capture", cuda_err_);
        }
        if (compute_logits && head_n > 0) {
            bf16_linear(d_sub_in_f32_ + static_cast<size_t>(head_row0) * H, model_.lm_head(), d_logits_, head_n);
            kernels::logit_softcap_f32(d_logits_, static_cast<int64_t>(head_n) * m.unpadded_vocab_size,
                                       m.final_logit_softcapping, stream_);
            last_logits_rows_ = head_n;
        }
    }
}

model::Result InklingSession::run_forward(const std::vector<SegSpec>& segs, bool compute_logits,
                                          int head_row0, int head_n, bool is_prefill) {
    if (segs.empty()) return {};
    int total_T = 0;
    for (const auto& s : segs) total_T += s.n_tokens;
    if (total_T <= 0) return {};

    int max_splits_launch = 0;
    if (model::Result st = stage_forward_inputs(segs, total_T, max_splits_launch); !st.ok()) return st;

    if (!model_.all_experts_resident() && !doorbell_) ensure_doorbell();
    const bool can_graph = !is_prefill && segs.size() == 1 && segs[0].session == this &&
                           total_T <= kMaxBatchRows &&
                           (model_.all_experts_resident() || doorbell_ != nullptr) &&
                           !moengine::core::diagnostics().profile;

    if (!can_graph) {
        launch_forward_body(segs, total_T, max_splits_launch, compute_logits, head_row0, head_n, is_prefill);
    } else {
        model::GraphLru<core::CapturedGraph>::Key gkey = {
            static_cast<uint64_t>(total_T),
            static_cast<uint64_t>(max_splits_launch),
            static_cast<uint64_t>(compute_logits ? 1 : 0),
            static_cast<uint64_t>(head_row0),
            static_cast<uint64_t>(head_n),
        };
        std::string gerr;
        if (core::CapturedGraph* g = decode_graphs_.find(gkey)) {
            if (!g->launch(stream_, gerr)) {
                return {model::Status::Error, "inkling2: decode graph launch failed: " + gerr};
            }
            if (compute_logits && head_n > 0) last_logits_rows_ = head_n;
        } else if (uint8_t* seen = decode_seen_.find(gkey); seen == nullptr) {
            decode_seen_.insert(std::move(gkey), uint8_t(model::BatchShared::kSeenOnce));
            launch_forward_body(segs, total_T, max_splits_launch, compute_logits, head_row0, head_n, is_prefill);
        } else if (*seen == model::BatchShared::kGraphless ||
                   model::batch_capture_held().load(std::memory_order_relaxed)) {
            launch_forward_body(segs, total_T, max_splits_launch, compute_logits, head_row0, head_n, is_prefill);
        } else {
            // Run this step eagerly first, then capture the identical body for subsequent steps.
            launch_forward_body(segs, total_T, max_splits_launch, compute_logits, head_row0, head_n, is_prefill);
            if (!cuda_err_.empty()) {
                return {model::Status::Error, cuda_err_};
            }
            core::CapturedGraph fresh;
            if (!fresh.begin(stream_, gerr)) {
                return {model::Status::Error, "inkling2: decode graph begin failed: " + gerr};
            }
            launch_forward_body(segs, total_T, max_splits_launch, compute_logits, head_row0, head_n, is_prefill);
            if (!cuda_err_.empty()) {
                cudaGraph_t dropped = nullptr;
                cudaStreamEndCapture(static_cast<cudaStream_t>(stream_), &dropped);
                if (dropped) cudaGraphDestroy(dropped);
                (void) cudaGetLastError();
                return {model::Status::Error, cuda_err_};
            }
            if (!fresh.end(stream_, gerr)) {
                if (fresh.status() == cudaErrorMemoryAllocation) {
                    (void) cudaGetLastError();
                    *seen = model::BatchShared::kGraphless;
                } else {
                    return {model::Status::Error, "inkling2: decode graph end failed: " + gerr};
                }
            } else {
                decode_graphs_.insert(std::move(gkey), std::move(fresh));
            }
        }
    }

    if (!cuda_err_.empty()) {
        return {model::Status::Error, cuda_err_};
    }
    return {};
}

model::Result InklingSession::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0 || r.n_tokens > kMaxBatchRows) {
        return {model::Status::Error, "inkling2: decode_window n_tokens out of range"};
    }
    if (model::Result kv = ensure_kv_capacity(r.pos + r.n_tokens); !kv.ok()) return kv;

    const bool need_head = (r.row_tokens != nullptr) || (r.next_token != nullptr) || (r.logits != nullptr);
    const int head_row0 = r.row_tokens ? 0 : (r.n_tokens - 1);
    const int head_n = r.row_tokens ? r.n_tokens : (need_head ? 1 : 0);

    std::vector<SegSpec> segs = {SegSpec{this, r.tokens, r.n_tokens, r.pos}};
    model::Result res = run_forward(segs, need_head, head_row0, head_n, /*is_prefill=*/false);
    if (!res.ok()) return res;
    win_pos_ = r.pos;
    win_T_ = r.n_tokens;
    win_row0_ = 0;
    win_taps_valid_ = model_.dspark_enabled();

    logit_row_base_ = 0;
    const int V = model_.meta().unpadded_vocab_size;
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);

    if (r.logits != nullptr && head_n > 0) {
        const int last_idx = head_n - 1;
        if (cudaMemcpyAsync(r.logits, d_logits_ + static_cast<size_t>(last_idx) * V,
                            static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, cu) != cudaSuccess) {
            return {model::Status::Error, "inkling2: logits D2H copy failed"};
        }
    }

    if (r.next_token != nullptr || r.row_tokens != nullptr) {
        const int n_draw = r.row_tokens ? r.n_tokens : 1;
        const int32_t* hist_dev = nullptr;
        int hist_len = 0;
        if (r.history != nullptr && r.history_len > 0) {
            hist_len = r.history_len;
            const size_t total_hist = static_cast<size_t>(n_draw) * static_cast<size_t>(hist_len);
            if (total_hist > history_cap_) {
                if (d_history_) {
                    cudaFree(d_history_);
                    d_history_ = nullptr;
                    history_cap_ = 0;
                }
                if (cudaMalloc(&d_history_, total_hist * sizeof(int32_t)) != cudaSuccess) {
                    return {model::Status::Error, "inkling2: sampler history alloc failed"};
                }
                history_cap_ = total_hist;
            }
            if (cudaMemcpyAsync(d_history_, r.history, total_hist * sizeof(int32_t),
                                cudaMemcpyHostToDevice, cu) != cudaSuccess) {
                return {model::Status::Error, "inkling2: sampler history H2D failed"};
            }
            hist_dev = d_history_;
        }

        moengine::kernels::SamplerParams sp = r.sampling ? *r.sampling : moengine::kernels::SamplerParams{.greedy = true};
        sp.logit_bias = has_logit_bias_ ? d_logit_bias_ : nullptr;
        if (!sp.greedy && sp.temperature > 0.0f &&
            moengine::kernels::sampler_list_len(sp.top_k, V) > moengine::kernels::kSamplerNarrowMax) {
            if (!moengine::kernels::sampler_wide_reserve(V, stream_)) {
                return {model::Status::Error, "inkling2: sampler wide reserve failed"};
            }
        }
        moengine::kernels::sample_tokens(d_logits_, n_draw, V, hist_dev, hist_len, sp, d_sample_out_, stream_);
        if (cudaMemcpyAsync(h_sample_out_, d_sample_out_, static_cast<size_t>(n_draw) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, cu) != cudaSuccess) {
            return {model::Status::Error, "inkling2: sample readback D2H failed"};
        }
        // sync-ok: synchronous return of sampled token(s) to serve loop
        if (cudaStreamSynchronize(cu) != cudaSuccess) {
            return {model::Status::Error, "inkling2: decode stream sync failed"};
        }
        if (r.row_tokens) {
            for (int i = 0; i < n_draw; ++i) r.row_tokens[i] = h_sample_out_[i];
        }
        if (r.next_token) *r.next_token = h_sample_out_[n_draw - 1];
    } else if (r.logits != nullptr) {
        // sync-ok: synchronous return of logits to caller
        if (cudaStreamSynchronize(cu) != cudaSuccess) {
            return {model::Status::Error, "inkling2: logits stream sync failed"};
        }
    }
    return {};
}

model::Result InklingSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {};
    if (model::Result kv = ensure_kv_capacity(r.pos + r.n_tokens); !kv.ok()) return kv;

    // Chunk cleanly on host at up to kSubChunk (2048), falling back to 1024/512 if VRAM is tight at huge contexts.
    // With spilled experts a short prompt is far cheaper through the decode windows (routing only the experts it
    // touches and never staging the whole layer's spill): up to 128 tokens avoids the fixed multi-GiB staging cost.
    if (r.tokens != nullptr && r.n_tokens <= 128 && !model_.all_experts_resident()) {
        for (int off = 0; off < r.n_tokens; off += kMaxBatchRows) {
            const int tn = std::min(kMaxBatchRows, r.n_tokens - off);
            std::vector<SegSpec> segs = {SegSpec{this, r.tokens + off, tn, r.pos + off}};
            model::Result res = run_forward(segs, /*compute_logits=*/false, 0, 0, /*is_prefill=*/false);
            if (!res.ok()) return res;
            if (model_.dspark_enabled()) {
                dspark_commit_taps(0, tn, r.pos + off);
                if (!cuda_err_.empty()) return {model::Status::Error, cuda_err_};
            }
        }
        if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)) != cudaSuccess)
            return {model::Status::Error, "inkling2: prefill stream sync failed"};
        return {};
    }
    int step_chunk = std::min(kSubChunk, r.n_tokens);
    if (step_chunk > chunk_cap()) {
        while (step_chunk > kBaseScratch && !ensure_shared_scratch(step_chunk)) {
            step_chunk = std::max(kBaseScratch, step_chunk / 2);
        }
    }
    if (!model_.all_experts_resident() && r.n_tokens > kMaxBatchRows) {
        // Reserve VRAM for the per-layer spilled-expert stage arena.  At long contexts the full KV cache has
        // already claimed most of VRAM; the prompt scratch is sized in proportion to the chunk, so shrink the
        // chunk until the encoder scratch leaves room for a full layer's stage (the largest expert format).
        const uint64_t max_blob = std::max(model_.nvfp4_blob_bytes(), model_.mxfp8_blob_bytes());
        const uint64_t stage_reserve = static_cast<uint64_t>(model_.meta().n_routed_experts) * max_blob + (64ull << 20);
        auto fits_stage = [&](int T) {
            if (!ensure_shared_scratch(T)) return false;
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return true;
            return free_b >= stage_reserve;
        };
        if (!fits_stage(step_chunk)) {
            free_shared_scratch();
            int lo = kBaseScratch, hi = step_chunk - 64, best = kBaseScratch;
            while (lo <= hi) {
                int mid = (lo + hi) / 2;
                mid = (mid / 64) * 64;
                if (mid < lo) mid = (lo + 63) / 64 * 64;
                if (mid > hi) break;
                if (fits_stage(mid)) {
                    best = mid;
                    lo = mid + 64;
                } else {
                    hi = mid - 64;
                }
                free_shared_scratch();
            }
            step_chunk = std::min(step_chunk, std::max(256, best));
            if (!ensure_shared_scratch(step_chunk)) {
                while (step_chunk > kBaseScratch && !ensure_shared_scratch(step_chunk)) {
                    step_chunk = std::max(kBaseScratch, step_chunk / 2);
                }
            }
            moengine::log::info("moengine inkling2",
                                "prefill chunk %d tokens: reserves %.0f MiB VRAM for spilled-expert staging",
                                step_chunk, (double) stage_reserve / 1048576.0);
        }
    }
    for (int off = 0; off < r.n_tokens; off += step_chunk) {
        const int tn = std::min(step_chunk, r.n_tokens - off);
        moengine::core::progress_at("reading the prompt, from token", r.pos + off);
        moengine::core::progress_beat();
        std::vector<SegSpec> segs = {SegSpec{this, r.tokens + off, tn, r.pos + off}};
        model::Result res = run_forward(segs, /*compute_logits=*/false, 0, 0, /*is_prefill=*/true);
        if (!res.ok()) return res;
        if (model_.dspark_enabled()) {
            dspark_commit_taps(0, tn, r.pos + off);
            if (!cuda_err_.empty()) return {model::Status::Error, cuda_err_};
        }
        moengine::core::progress_beat();
    }
    // sync-ok: prefill chunk completion barrier before returning to serve loop
    if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)) != cudaSuccess) {
        return {model::Status::Error, "inkling2: prefill stream sync failed"};
    }
    // The prompt's large scratch (and any per-layer staged expert arena) borrowed VRAM from the expert caches;
    // release them and restore the cached experts so decode keeps its full resident set.
    if (r.n_tokens > kMaxBatchRows && !shared_owner_) {
        if (moe_) moe_->release();
        free_shared_scratch();
        model_.regrow_expert_caches();
    }
    return {};
}

model::Result InklingSession::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                           model::ImageGrid& grid) {
    return model_.encode_image(data, bytes, rows, n_rows, grid);
}

void InklingSession::images_done() {
    model_.images_done();
}

model::Result InklingSession::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid /*grid*/) {
    if (!model_.vision_enabled()) {
        return {model::Status::NotImplemented, "inkling2: started without --vision"};
    }
    if (n_rows <= 0 || rows == nullptr) return {};
    if (model::Result kv = ensure_kv_capacity(pos + n_rows); !kv.ok()) return kv;

    const int H = model_.meta().hidden_size;
    int step_chunk = std::min(kSubChunk, n_rows);
    if (step_chunk > chunk_cap()) {
        while (step_chunk > kBaseScratch && !ensure_shared_scratch(step_chunk)) {
            step_chunk = std::max(kBaseScratch, step_chunk / 2);
        }
    }
    for (int off = 0; off < n_rows; off += step_chunk) {
        const int tn = std::min(step_chunk, n_rows - off);
        moengine::core::progress_at("reading the prompt, from token", pos + off);
        moengine::core::progress_beat();
        std::vector<SegSpec> segs = {
            SegSpec{this, nullptr, tn, pos + off, rows + static_cast<size_t>(off) * static_cast<size_t>(H)}};
        model::Result res = run_forward(segs, /*compute_logits=*/false, 0, 0, /*is_prefill=*/true);
        if (!res.ok()) return res;
        if (model_.dspark_enabled()) {
            dspark_commit_taps(0, tn, pos + off);
            if (!cuda_err_.empty()) return {model::Status::Error, cuda_err_};
        }
        moengine::core::progress_beat();
    }
    // sync-ok: vision embeddings prefill barrier before returning to serve loop
    if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)) != cudaSuccess) {
        return {model::Status::Error, "inkling2: prefill_embeddings stream sync failed"};
    }
    return {};
}

model::Result InklingSession::copy_logits(int row, float* out) {
    const int V = model_.meta().unpadded_vocab_size;
    const int idx = logit_row_base_ + row;
    if (idx < 0 || idx >= last_logits_rows_ || !out) {
        return {model::Status::Error, "inkling2: copy_logits row out of range"};
    }
    // sync-ok: explicit host readback API
    if (cudaMemcpyAsync(out, d_logits_ + static_cast<size_t>(idx) * V,
                        static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost,
                        static_cast<cudaStream_t>(stream_)) != cudaSuccess ||
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)) != cudaSuccess) {
        return {model::Status::Error, "inkling2: copy_logits D2H failed"};
    }
    return {};
}

model::Result InklingSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (n <= 0 || !out) return {};
    const int V = model_.meta().unpadded_vocab_size;
    const int base = logit_row_base_ + row0;
    if (base < 0 || base + n > last_logits_rows_) {
        return {model::Status::Error, "inkling2: row_logprobs row out of range"};
    }
    const size_t need_scratch = moengine::kernels::row_logprobs_scratch_floats(n, V);
    if (need_scratch > lp_scratch_floats_) {
        if (d_lp_scratch_) {
            cudaFree(d_lp_scratch_);
            d_lp_scratch_ = nullptr;
            lp_scratch_floats_ = 0;
        }
        if (cudaMalloc(&d_lp_scratch_, need_scratch * sizeof(float)) != cudaSuccess) {
            return {model::Status::Error, "inkling2: row_logprobs scratch alloc failed"};
        }
        lp_scratch_floats_ = need_scratch;
    }
    if (n > lp_cap_rows_) {
        if (d_lp_picks_) {
            cudaFree(d_lp_picks_);
            d_lp_picks_ = nullptr;
        }
        if (d_lp_out_) {
            cudaFree(d_lp_out_);
            d_lp_out_ = nullptr;
        }
        lp_cap_rows_ = 0;
        if (cudaMalloc(&d_lp_picks_, static_cast<size_t>(n) * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_lp_out_, static_cast<size_t>(n) * moengine::kernels::kLogprobStride * sizeof(float)) !=
                cudaSuccess) {
            if (d_lp_picks_) { cudaFree(d_lp_picks_); d_lp_picks_ = nullptr; }
            if (d_lp_out_) { cudaFree(d_lp_out_); d_lp_out_ = nullptr; }
            return {model::Status::Error, "inkling2: row_logprobs buffer alloc failed"};
        }
        lp_cap_rows_ = n;
    }
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    if (cudaMemcpyAsync(d_lp_picks_, picks, static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, cu) !=
        cudaSuccess) {
        return {model::Status::Error, "inkling2: row_logprobs picks H2D failed"};
    }
    moengine::kernels::row_logprobs(d_logits_ + static_cast<size_t>(base) * V, n, V, d_lp_picks_, top, d_lp_out_,
                                    d_lp_scratch_, stream_);
    if (cudaMemcpyAsync(out, d_lp_out_,
                        static_cast<size_t>(n) * moengine::kernels::kLogprobStride * sizeof(float),
                        cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
        cudaStreamSynchronize(cu) != cudaSuccess) {  // sync-ok: explicit host readback API
        return {model::Status::Error, "inkling2: row_logprobs D2H failed"};
    }
    return {};
}

model::Result InklingSession::set_logit_bias(const float* bias) {
    const int V = model_.meta().unpadded_vocab_size;
    if (!bias) {
        has_logit_bias_ = false;
        return {};
    }
    if (!d_logit_bias_) {
        if (cudaMalloc(&d_logit_bias_, static_cast<size_t>(V) * sizeof(float)) != cudaSuccess) {
            return {model::Status::Error, "inkling2: logit_bias alloc failed"};
        }
    }
    if (cudaMemcpyAsync(d_logit_bias_, bias, static_cast<size_t>(V) * sizeof(float),
                        cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream_)) != cudaSuccess ||
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)) != cudaSuccess) {
        return {model::Status::Error, "inkling2: logit_bias H2D failed"};
    }
    has_logit_bias_ = true;
    return {};
}

model::Result InklingSession::resample_row(int row, const float* bias, int32_t& token) {
    const int V = model_.meta().unpadded_vocab_size;
    const int idx = logit_row_base_ + row;
    if (idx < 0 || idx >= last_logits_rows_) {
        return {model::Status::Error, "inkling2: resample_row out of range"};
    }
    std::vector<float> host_logits(static_cast<size_t>(V));
    if (model::Result r = copy_logits(row, host_logits.data()); !r.ok()) return r;
    int best = 0;
    float best_v = -INFINITY;
    for (int i = 0; i < V; ++i) {
        const float v = host_logits[static_cast<size_t>(i)] + (bias ? bias[i] : 0.0f);
        if (v > best_v) {
            best_v = v;
            best = i;
        }
    }
    token = best;
    return {};
}

// ---- BatchSession hooks (width-invariant concurrent decode across active slots) ----

bool InklingSession::batch_captured() const {
    return model_.all_experts_resident() && !moengine::core::diagnostics().profile;
}

bool InklingSession::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    model::Result res = ensure_kv_capacity(r.pos + r.n_tokens);
    if (!res.ok()) {
        err = res.message;
        return false;
    }
    return true;
}

bool InklingSession::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key,
                                 std::string& err) {
    batch_segs_.clear();
    batch_segs_.reserve(static_cast<size_t>(v.n));
    int total_rows = 0;
    for (int i = 0; i < v.n; ++i) {
        auto* ss = static_cast<InklingSession*>(v.ss[i]);
        ss->win_pos_ = v.reqs[i].pos;
        ss->win_T_ = v.reqs[i].n_tokens;
        ss->win_row0_ = total_rows;
        ss->win_taps_valid_ = model_.dspark_enabled();
        batch_segs_.push_back(SegSpec{ss, v.reqs[i].tokens, v.reqs[i].n_tokens, v.reqs[i].pos});
        total_rows += v.reqs[i].n_tokens;
    }
    batch_total_T_ = total_rows;
    model::Result res = stage_forward_inputs(batch_segs_, batch_total_T_, batch_max_splits_);
    if (!res.ok()) {
        err = res.message;
        return false;
    }
    key.push_back(static_cast<uint64_t>(batch_max_splits_));
    return true;
}

bool InklingSession::batch_forward(const model::BatchView& /*v*/, std::string& err) {
    cuda_err_.clear();
    launch_forward_body(batch_segs_, batch_total_T_, batch_max_splits_, /*compute_logits=*/true, 0, batch_total_T_,
                        /*is_prefill=*/false);
    if (!cuda_err_.empty()) {
        err = cuda_err_;
        return false;
    }
    return true;
}

void InklingSession::batch_take(const model::BatchView& v, int i) {
    auto* leader = static_cast<InklingSession*>(v.ss[0]);
    const int row0 = v.w.segs[static_cast<size_t>(i)].row0;
    const int rows = v.w.segs[static_cast<size_t>(i)].rows;
    logit_row_base_ = row0;
    last_logits_rows_ = leader->batch_total_T_;
    if (v.reqs[i].logits != nullptr) {
        const int V = model_.meta().unpadded_vocab_size;
        const int last_row = row0 + rows - 1;
        if (cudaMemcpyAsync(v.reqs[i].logits, leader->d_logits_ + static_cast<size_t>(last_row) * V,
                            static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
            cuda_err_ = "inkling2: batch_take logits D2H failed";
        }
    }
}

const int32_t* InklingSession::batch_draw(const model::BatchView& v, int i, std::string& err) {
    auto* leader = static_cast<InklingSession*>(v.ss[0]);
    const int V = model_.meta().unpadded_vocab_size;
    const int row0 = v.w.segs[static_cast<size_t>(i)].row0;
    const int rows = v.w.segs[static_cast<size_t>(i)].rows;
    const int n_draw = v.reqs[i].row_tokens ? rows : 1;
    const int draw_row0 = v.reqs[i].row_tokens ? row0 : (row0 + rows - 1);

    moengine::kernels::SamplerParams sp =
        v.reqs[i].sampling ? *v.reqs[i].sampling : moengine::kernels::SamplerParams{.greedy = true};
    const int32_t* hist_dev = nullptr;
    int hist_len = 0;
    if (v.reqs[i].history != nullptr && v.reqs[i].history_len > 0) {
        hist_len = v.reqs[i].history_len;
        const size_t total_hist = static_cast<size_t>(n_draw) * static_cast<size_t>(hist_len);
        if (total_hist > history_cap_) {
            if (d_history_) {
                cudaFree(d_history_);
                d_history_ = nullptr;
                history_cap_ = 0;
            }
            if (cudaMalloc(&d_history_, total_hist * sizeof(int32_t)) != cudaSuccess) {
                err = "batch history alloc failed";
                return nullptr;
            }
            history_cap_ = total_hist;
        }
        if (cudaMemcpyAsync(d_history_, v.reqs[i].history, total_hist * sizeof(int32_t), cudaMemcpyHostToDevice,
                            v.stream) != cudaSuccess) {
            err = "batch history H2D failed";
            return nullptr;
        }
        hist_dev = d_history_;
    }
    sp.logit_bias = has_logit_bias_ ? d_logit_bias_ : nullptr;
    if (!sp.greedy && sp.temperature > 0.0f &&
        moengine::kernels::sampler_list_len(sp.top_k, V) > moengine::kernels::kSamplerNarrowMax) {
        if (!moengine::kernels::sampler_wide_reserve(V, v.stream)) {
            err = "batch sampler wide reserve failed";
            return nullptr;
        }
    }
    moengine::kernels::sample_tokens(leader->d_logits_ + static_cast<size_t>(draw_row0) * V, n_draw, V, hist_dev,
                                     hist_len, sp, leader->d_sample_out_ + draw_row0, v.stream);
    if (cudaMemcpyAsync(leader->h_sample_out_ + draw_row0, leader->d_sample_out_ + draw_row0,
                        static_cast<size_t>(n_draw) * sizeof(int32_t), cudaMemcpyDeviceToHost, v.stream) !=
        cudaSuccess) {
        err = "batch sample_out D2H failed";
        return nullptr;
    }
    return leader->h_sample_out_ + draw_row0;
}

}  // namespace moengine::models::inkling2
