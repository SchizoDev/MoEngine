// src/models/inkling2/session_init.cpp - InklingSession lifecycle, shared scratch, SWA/conv rings, and telemetry.
#include <algorithm>
// Authored by Gemini (Antigravity).
#include "models/inkling2/session_internal.hpp"

namespace moengine::models::inkling2 {
namespace {

inline size_t align_up(size_t v, size_t a = 256) { return (v + a - 1) & ~(a - 1); }

}  // namespace

InklingSession::InklingSession(InklingModel& model, int64_t max_ctx) : model_(model), max_ctx_(max_ctx) {}

InklingSession::~InklingSession() {
    drain_stream();
    invalidate_decode_graphs();
    if (doorbell_) {
        doorbell_->stop();
        doorbell_.reset();
    }
    model_.unregister_session(this);
    if (shared_owner_) {
        auto& sibs = shared_owner_->shared_siblings_;
        sibs.erase(std::remove(sibs.begin(), sibs.end(), this), sibs.end());
    }
    if (!shared_owner_) {
        InklingSession* new_owner = nullptr;
        std::vector<InklingSession*> remaining;
        remaining.reserve(shared_siblings_.size());
        for (InklingSession* sib : shared_siblings_) {
            if (!sib) continue;
            if (!new_owner) new_owner = sib;
            else remaining.push_back(sib);
        }
        shared_siblings_.clear();
        if (new_owner) {
            new_owner->propagate_shared_from(this);
            new_owner->shared_owner_ = nullptr;
            new_owner->shared_siblings_ = std::move(remaining);
            for (InklingSession* sib : new_owner->shared_siblings_) {
                sib->propagate_shared_from(new_owner);
                sib->shared_owner_ = new_owner;
            }
            d_scratch_ = nullptr;
            h_tokens_ = nullptr;
            h_pos_ = nullptr;
            h_dspark_ctx_pos_ = nullptr;
            h_dspark_prev_tok_ = nullptr;
            h_dspark_pos0_ = nullptr;
            for (int ti = 0; ti < 4; ++ti) d_dspark_taps_[ti] = nullptr;
            moe_.reset();
            d_scratch_bytes_ = 0;
            scratch_cap_ = 0;
            cublas_ = nullptr;
        } else {
            free_shared_scratch();
            if (cublas_) {
                cublasDestroy(static_cast<cublasHandle_t>(cublas_));
                cublas_ = nullptr;
            }
        }
    }
    if (d_logit_bias_) cudaFree(d_logit_bias_);
    if (d_history_) cudaFree(d_history_);
    if (d_lp_scratch_) cudaFree(d_lp_scratch_);
    if (d_lp_picks_) cudaFree(d_lp_picks_);
    if (d_lp_out_) cudaFree(d_lp_out_);
    if (d_sample_out_) cudaFree(d_sample_out_);
    if (h_sample_out_) cudaFreeHost(h_sample_out_);
    if (swa_kv_arena_) cudaFree(swa_kv_arena_);
    if (conv_ring_arena_) cudaFree(conv_ring_arena_);
    if (dspark_swa_arena_) cudaFree(dspark_swa_arena_);
    if (d_dspark_frnn_) cudaFree(d_dspark_frnn_);
    dspark_full_k_.clear();
    dspark_full_v_.clear();
    full_k_.clear();
    full_v_.clear();
    if (d2h_ev_) cudaEventDestroy(static_cast<cudaEvent_t>(d2h_ev_));
    if (stream_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
}

void InklingSession::drain_stream() {
    if (stream_) {
        // sync-ok: drain compute stream before VMM shrink/drain/teardown
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
    }
}

void InklingSession::invalidate_decode_graphs() {
    decode_graphs_.clear();
    decode_seen_.clear();
    draft_graphs_.clear();
    draft_seen_.clear();
}

void InklingSession::reset_conv_rings() {
    if (conv_ring_arena_ && conv_ring_bytes_ > 0) {
        cudaMemsetAsync(conv_ring_arena_, 0, conv_ring_bytes_, static_cast<cudaStream_t>(stream_));
    }
}

bool InklingSession::alloc_shared_scratch(int T) {
    free_shared_scratch();
    const Inkling2Meta& m = model_.meta();
    const int H = m.hidden_size;
    const int n_heads = m.num_attention_heads;
    const int n_kv = m.num_key_value_heads;
    const int hd = m.head_dim;
    const int d_rel = m.d_rel;
    const int q_dim = n_heads * hd;
    const int kv_dim = n_kv * hd;
    const int q_side = q_dim + n_heads * d_rel + q_dim + n_heads;  // 6552
    const int n_stack = m.max_attn_res_blocks + 1;

    size_t cur = 0;
    auto res = [&](size_t bytes) {
        cur = align_up(cur);
        size_t off = cur;
        cur += bytes;
        return off;
    };

    const size_t o_tokens = res(static_cast<size_t>(T) * sizeof(int32_t));
    const size_t o_pos = res(static_cast<size_t>(T) * sizeof(int32_t));
    size_t o_stack[8] = {};
    for (int i = 0; i < n_stack; ++i) o_stack[i] = res(static_cast<size_t>(T) * H * sizeof(uint16_t));
    const size_t o_prelude = res(static_cast<size_t>(T) * H * sizeof(uint16_t));
    const size_t o_bank0 = res(static_cast<size_t>(T) * H * sizeof(uint16_t));
    const size_t o_bank1 = res(static_cast<size_t>(T) * H * sizeof(uint16_t));
    const size_t o_attn_out = res(static_cast<size_t>(T) * H * sizeof(uint16_t));
    const size_t o_sub_b = res(3ull * static_cast<size_t>(T) * H * sizeof(uint16_t));
    const size_t o_sub_f = res(3ull * static_cast<size_t>(T) * H * sizeof(float));
    const size_t o_pdest = res(3ull * static_cast<size_t>(T) * H * sizeof(float));
    const size_t o_msgs = res(4ull * static_cast<size_t>(T) * H * sizeof(float));
    const size_t o_cpair = res(3ull * static_cast<size_t>(T) * (2 * H) * sizeof(float));
    const size_t o_chid = res(3ull * static_cast<size_t>(T) * std::max(1, m.gate_rank) * sizeof(float));
    const size_t o_cgf = res(3ull * static_cast<size_t>(T) * (2 * H) * sizeof(float));
    const size_t o_yq = res(static_cast<size_t>(T) * (q_side + 2 * kv_dim) * sizeof(float));
    const size_t o_yk = res(static_cast<size_t>(T) * kv_dim * sizeof(float));
    const size_t o_yv = res(static_cast<size_t>(T) * kv_dim * sizeof(float));
    const size_t o_kdyn = res(static_cast<size_t>(T) * (n_kv * 4) * sizeof(float));
    const size_t o_vdyn = res(static_cast<size_t>(T) * (n_kv * 4) * sizeof(float));
    const size_t o_qprep = res(static_cast<size_t>(T) * q_dim * sizeof(float));
    const size_t o_qprepb = res(static_cast<size_t>(T) * q_dim * sizeof(uint16_t));
    const size_t o_rprep = res(static_cast<size_t>(T) * (n_heads * d_rel) * sizeof(float));
    const size_t o_rbias = res(static_cast<size_t>(T) * n_heads * m.rel_extent * sizeof(float));
    const size_t o_ascr = res(kernels::attn_decode_scratch_bytes(std::min(T, kMaxBatchRows), n_heads, hd));
    const size_t kv_row_b = static_cast<size_t>(model_.kv_row_bytes(kv_dim));
    const size_t prefill_swa_bytes =
        (T > kMaxBatchRows) ? (static_cast<size_t>(m.sliding_window_size + T) * kv_row_b) : 0u;
    const size_t o_pswa_k = res(prefill_swa_bytes);
    const size_t o_pswa_v = res(prefill_swa_bytes);
    const size_t o_araw = res(static_cast<size_t>(T) * q_dim * sizeof(float));
    const size_t o_pout = res(static_cast<size_t>(T) * H * sizeof(float));
    size_t max_k = static_cast<size_t>(std::max({q_dim, 2 * H}));
    if (model_.dspark_enabled()) {
        max_k = std::max(max_k, static_cast<size_t>(model_.dspark().intermediate_size));
    }
    const size_t o_gact = res(static_cast<size_t>(T) * max_k * sizeof(uint16_t));
    const size_t o_logits = res(static_cast<size_t>(kMaxBatchRows) * m.unpadded_vocab_size * sizeof(float));

    // Shared DSpark buffers (allocated only when DSpark drafter is loaded).
    size_t o_ds_taps[4] = {};
    size_t o_ds_res = 0, o_ds_h = 0, o_ds_qkv = 0, o_ds_q = 0, o_ds_k = 0, o_ds_v = 0;
    size_t o_ds_attn = 0, o_ds_mlp_gu = 0, o_ds_mlp_h = 0, o_ds_ctx_h = 0, o_ds_kv_ctx = 0;
    size_t o_ds_ctx_pos = 0, o_ds_logits = 0, o_ds_rnn_cat = 0, o_ds_rnn_ctx = 0;
    size_t o_ds_state[2] = {};
    size_t o_ds_latent = 0, o_ds_blk_val = 0, o_ds_blk_idx = 0, o_ds_blk_sum = 0;
    size_t o_ds_prev = 0, o_ds_pos0 = 0, o_ds_drafts = 0, o_ds_confs = 0;
    if (model_.dspark_enabled()) {
        const DsparkWeights& ds = model_.dspark();
        const int W = ds.block_size;
        const int Q = ds.num_drafts;
        const int R = ds.markov_rank;
        const int dq = ds.num_heads * ds.head_dim;
        const int dkv = ds.num_kv_heads * ds.head_dim;
        const int V = m.unpadded_vocab_size;
        const int nblk = (V + 7) / 8;
        for (int ti = 0; ti < 4; ++ti) o_ds_taps[ti] = res(static_cast<size_t>(T) * H * sizeof(uint16_t));
        o_ds_res = res(static_cast<size_t>(W) * H * sizeof(uint16_t));
        o_ds_h = res(static_cast<size_t>(W) * H * sizeof(float));
        o_ds_qkv = res(static_cast<size_t>(W) * (dq + 2 * dkv) * sizeof(float));
        o_ds_q = res(static_cast<size_t>(W) * dq * sizeof(uint16_t));
        o_ds_k = res(static_cast<size_t>(W) * dkv * sizeof(uint16_t));
        o_ds_v = res(static_cast<size_t>(W) * dkv * sizeof(uint16_t));
        o_ds_attn = res(static_cast<size_t>(W) * dq * sizeof(float));
        o_ds_mlp_gu = res(static_cast<size_t>(W) * (2 * ds.intermediate_size) * sizeof(float));
        o_ds_mlp_h = res(static_cast<size_t>(W) * ds.intermediate_size * sizeof(float));
        o_ds_ctx_h = res(static_cast<size_t>(kDsparkCtxChunk) * H * sizeof(float));
        o_ds_kv_ctx = res(static_cast<size_t>(kDsparkCtxChunk) * (2 * dkv) * sizeof(float));
        o_ds_ctx_pos = res(static_cast<size_t>(kDsparkCtxChunk) * sizeof(int32_t));
        o_ds_logits = res(static_cast<size_t>(Q) * V * sizeof(float));
        o_ds_rnn_cat = res(static_cast<size_t>(Q) * (2 * H) * sizeof(float));
        o_ds_rnn_ctx = res(static_cast<size_t>(Q) * (3 * R) * sizeof(float));
        o_ds_state[0] = res(static_cast<size_t>(R) * sizeof(uint16_t));
        o_ds_state[1] = res(static_cast<size_t>(R) * sizeof(uint16_t));
        o_ds_latent = res(static_cast<size_t>(R) * sizeof(float));
        o_ds_blk_val = res(static_cast<size_t>(nblk) * sizeof(float));
        o_ds_blk_idx = res(static_cast<size_t>(nblk) * sizeof(int32_t));
        o_ds_blk_sum = res(static_cast<size_t>(nblk) * sizeof(float));
        o_ds_prev = res(sizeof(int32_t));
        o_ds_pos0 = res(sizeof(int64_t));
        o_ds_drafts = res(static_cast<size_t>(Q) * sizeof(int32_t));
        o_ds_confs = res(static_cast<size_t>(Q) * sizeof(float));
    }

    const size_t total = align_up(cur);
    if (cudaMalloc(&d_scratch_, total) != cudaSuccess) {
        d_scratch_ = nullptr;
        (void) cudaGetLastError();   // clear the failed-allocation error before caller retries after shedding
        return false;
    }
    d_scratch_bytes_ = total;
    scratch_cap_ = T;

    auto ptr = [&](size_t off) { return static_cast<uint8_t*>(d_scratch_) + off; };
    d_tokens_ = reinterpret_cast<int32_t*>(ptr(o_tokens));
    d_pos_ = reinterpret_cast<int32_t*>(ptr(o_pos));
    for (int i = 0; i < n_stack; ++i) d_stack_bf16_[i] = reinterpret_cast<uint16_t*>(ptr(o_stack[i]));
    d_prelude_bf16_ = reinterpret_cast<uint16_t*>(ptr(o_prelude));
    d_bank_bf16_[0] = reinterpret_cast<uint16_t*>(ptr(o_bank0));
    d_bank_bf16_[1] = reinterpret_cast<uint16_t*>(ptr(o_bank1));
    d_attn_out_bf16_ = reinterpret_cast<uint16_t*>(ptr(o_attn_out));
    d_sub_in_bf16_ = reinterpret_cast<uint16_t*>(ptr(o_sub_b));
    d_sub_in_f32_ = reinterpret_cast<float*>(ptr(o_sub_f));
    d_prelude_dest_f32_ = reinterpret_cast<float*>(ptr(o_pdest));
    d_messages_f32_ = reinterpret_cast<float*>(ptr(o_msgs));
    d_ctrl_pair_f32_ = reinterpret_cast<float*>(ptr(o_cpair));
    d_ctrl_hid_f32_ = reinterpret_cast<float*>(ptr(o_chid));
    d_ctrl_gf_f32_ = reinterpret_cast<float*>(ptr(o_cgf));
    d_yq_ = reinterpret_cast<float*>(ptr(o_yq));
    d_yk_ = reinterpret_cast<float*>(ptr(o_yk));
    d_yv_ = reinterpret_cast<float*>(ptr(o_yv));
    d_k_dyn_ = reinterpret_cast<float*>(ptr(o_kdyn));
    d_v_dyn_ = reinterpret_cast<float*>(ptr(o_vdyn));
    d_q_prep_ = reinterpret_cast<float*>(ptr(o_qprep));
    d_q_prep_bf16_ = reinterpret_cast<uint16_t*>(ptr(o_qprepb));
    d_r_prep_ = reinterpret_cast<float*>(ptr(o_rprep));
    d_rel_bias_ = reinterpret_cast<float*>(ptr(o_rbias));
    d_attn_scratch_ = ptr(o_ascr);
    d_prefill_swa_k_ = (prefill_swa_bytes > 0) ? ptr(o_pswa_k) : nullptr;
    d_prefill_swa_v_ = (prefill_swa_bytes > 0) ? ptr(o_pswa_v) : nullptr;
    d_attn_raw_ = reinterpret_cast<float*>(ptr(o_araw));
    d_proj_out_ = reinterpret_cast<float*>(ptr(o_pout));
    d_gemm_act_bf16_ = reinterpret_cast<uint16_t*>(ptr(o_gact));
    d_logits_ = reinterpret_cast<float*>(ptr(o_logits));

    if (model_.dspark_enabled()) {
        for (int ti = 0; ti < 4; ++ti) d_dspark_taps_[ti] = reinterpret_cast<uint16_t*>(ptr(o_ds_taps[ti]));
        d_dspark_res_ = reinterpret_cast<uint16_t*>(ptr(o_ds_res));
        d_dspark_h_ = reinterpret_cast<float*>(ptr(o_ds_h));
        d_dspark_qkv_ = reinterpret_cast<float*>(ptr(o_ds_qkv));
        d_dspark_q_ = reinterpret_cast<uint16_t*>(ptr(o_ds_q));
        d_dspark_k_ = reinterpret_cast<uint16_t*>(ptr(o_ds_k));
        d_dspark_v_ = reinterpret_cast<uint16_t*>(ptr(o_ds_v));
        d_dspark_attn_ = reinterpret_cast<float*>(ptr(o_ds_attn));
        d_dspark_mlp_gu_ = reinterpret_cast<float*>(ptr(o_ds_mlp_gu));
        d_dspark_mlp_h_ = reinterpret_cast<float*>(ptr(o_ds_mlp_h));
        d_dspark_ctx_h_ = reinterpret_cast<float*>(ptr(o_ds_ctx_h));
        d_dspark_kv_ctx_ = reinterpret_cast<float*>(ptr(o_ds_kv_ctx));
        d_dspark_ctx_pos_ = reinterpret_cast<int32_t*>(ptr(o_ds_ctx_pos));
        d_dspark_logits_ = reinterpret_cast<float*>(ptr(o_ds_logits));
        d_dspark_rnn_cat_ = reinterpret_cast<float*>(ptr(o_ds_rnn_cat));
        d_dspark_rnn_ctx_ = reinterpret_cast<float*>(ptr(o_ds_rnn_ctx));
        d_dspark_state_[0] = reinterpret_cast<uint16_t*>(ptr(o_ds_state[0]));
        d_dspark_state_[1] = reinterpret_cast<uint16_t*>(ptr(o_ds_state[1]));
        d_dspark_latent_ = reinterpret_cast<float*>(ptr(o_ds_latent));
        d_dspark_blk_val_ = reinterpret_cast<float*>(ptr(o_ds_blk_val));
        d_dspark_blk_idx_ = reinterpret_cast<int32_t*>(ptr(o_ds_blk_idx));
        d_dspark_blk_sum_ = reinterpret_cast<float*>(ptr(o_ds_blk_sum));
        d_dspark_prev_tok_ = reinterpret_cast<int32_t*>(ptr(o_ds_prev));
        d_dspark_pos0_ = reinterpret_cast<int64_t*>(ptr(o_ds_pos0));
        d_dspark_drafts_ = reinterpret_cast<int32_t*>(ptr(o_ds_drafts));
        d_dspark_confs_ = reinterpret_cast<float*>(ptr(o_ds_confs));
        if (cudaHostAlloc(&h_dspark_ctx_pos_, static_cast<size_t>(kDsparkCtxChunk) * sizeof(int32_t),
                          cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_dspark_prev_tok_, sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_dspark_pos0_, sizeof(int64_t), cudaHostAllocDefault) != cudaSuccess) {
            free_shared_scratch();
            return false;
        }
    }

    if (cudaHostAlloc(&h_tokens_, static_cast<size_t>(T) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_pos_, static_cast<size_t>(T) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        free_shared_scratch();
        return false;
    }

    if (!moe_) moe_ = std::make_shared<InklingMoeScratch>();
    std::string merr;
    if (!moe_->allocate(T, m.n_routed_experts, m.num_experts_per_tok, H, m.intermediate_size, merr)) {
        free_shared_scratch();
        return false;
    }
    return true;
}

void InklingSession::free_shared_scratch() {
    if (d_scratch_) {
        cudaFree(d_scratch_);
        d_scratch_ = nullptr;
    }
    if (h_tokens_) {
        cudaFreeHost(h_tokens_);
        h_tokens_ = nullptr;
    }
    if (h_pos_) {
        cudaFreeHost(h_pos_);
        h_pos_ = nullptr;
    }
    if (h_dspark_ctx_pos_) {
        cudaFreeHost(h_dspark_ctx_pos_);
        h_dspark_ctx_pos_ = nullptr;
    }
    if (h_dspark_prev_tok_) {
        cudaFreeHost(h_dspark_prev_tok_);
        h_dspark_prev_tok_ = nullptr;
    }
    if (h_dspark_pos0_) {
        cudaFreeHost(h_dspark_pos0_);
        h_dspark_pos0_ = nullptr;
    }
    for (int ti = 0; ti < 4; ++ti) d_dspark_taps_[ti] = nullptr;
    if (moe_) moe_->release();
    d_scratch_bytes_ = 0;
    scratch_cap_ = 0;
}

void InklingSession::propagate_shared_from(const InklingSession* owner) {
    if (!owner) return;
    scratch_cap_ = owner->scratch_cap_;
    d_scratch_ = owner->d_scratch_;
    d_scratch_bytes_ = owner->d_scratch_bytes_;
    d_tokens_ = owner->d_tokens_;
    d_pos_ = owner->d_pos_;
    h_tokens_ = owner->h_tokens_;
    h_pos_ = owner->h_pos_;
    for (int i = 0; i < 8; ++i) d_stack_bf16_[i] = owner->d_stack_bf16_[i];
    d_prelude_bf16_ = owner->d_prelude_bf16_;
    d_bank_bf16_[0] = owner->d_bank_bf16_[0];
    d_bank_bf16_[1] = owner->d_bank_bf16_[1];
    d_attn_out_bf16_ = owner->d_attn_out_bf16_;
    d_sub_in_bf16_ = owner->d_sub_in_bf16_;
    d_sub_in_f32_ = owner->d_sub_in_f32_;
    d_prelude_dest_f32_ = owner->d_prelude_dest_f32_;
    d_messages_f32_ = owner->d_messages_f32_;
    d_ctrl_pair_f32_ = owner->d_ctrl_pair_f32_;
    d_ctrl_hid_f32_ = owner->d_ctrl_hid_f32_;
    d_ctrl_gf_f32_ = owner->d_ctrl_gf_f32_;
    d_yq_ = owner->d_yq_;
    d_yk_ = owner->d_yk_;
    d_yv_ = owner->d_yv_;
    d_k_dyn_ = owner->d_k_dyn_;
    d_v_dyn_ = owner->d_v_dyn_;
    d_q_prep_ = owner->d_q_prep_;
    d_q_prep_bf16_ = owner->d_q_prep_bf16_;
    d_r_prep_ = owner->d_r_prep_;
    d_rel_bias_ = owner->d_rel_bias_;
    d_attn_scratch_ = owner->d_attn_scratch_;
    d_prefill_swa_k_ = owner->d_prefill_swa_k_;
    d_prefill_swa_v_ = owner->d_prefill_swa_v_;
    d_attn_raw_ = owner->d_attn_raw_;
    d_proj_out_ = owner->d_proj_out_;
    d_gemm_act_bf16_ = owner->d_gemm_act_bf16_;
    d_logits_ = owner->d_logits_;
    for (int ti = 0; ti < 4; ++ti) d_dspark_taps_[ti] = owner->d_dspark_taps_[ti];
    d_dspark_res_ = owner->d_dspark_res_;
    d_dspark_h_ = owner->d_dspark_h_;
    d_dspark_qkv_ = owner->d_dspark_qkv_;
    d_dspark_q_ = owner->d_dspark_q_;
    d_dspark_k_ = owner->d_dspark_k_;
    d_dspark_v_ = owner->d_dspark_v_;
    d_dspark_attn_ = owner->d_dspark_attn_;
    d_dspark_mlp_gu_ = owner->d_dspark_mlp_gu_;
    d_dspark_mlp_h_ = owner->d_dspark_mlp_h_;
    d_dspark_ctx_h_ = owner->d_dspark_ctx_h_;
    d_dspark_kv_ctx_ = owner->d_dspark_kv_ctx_;
    d_dspark_ctx_pos_ = owner->d_dspark_ctx_pos_;
    h_dspark_ctx_pos_ = owner->h_dspark_ctx_pos_;
    d_dspark_logits_ = owner->d_dspark_logits_;
    d_dspark_rnn_cat_ = owner->d_dspark_rnn_cat_;
    d_dspark_rnn_ctx_ = owner->d_dspark_rnn_ctx_;
    d_dspark_state_[0] = owner->d_dspark_state_[0];
    d_dspark_state_[1] = owner->d_dspark_state_[1];
    d_dspark_latent_ = owner->d_dspark_latent_;
    d_dspark_blk_val_ = owner->d_dspark_blk_val_;
    d_dspark_blk_idx_ = owner->d_dspark_blk_idx_;
    d_dspark_blk_sum_ = owner->d_dspark_blk_sum_;
    d_dspark_prev_tok_ = owner->d_dspark_prev_tok_;
    h_dspark_prev_tok_ = owner->h_dspark_prev_tok_;
    d_dspark_pos0_ = owner->d_dspark_pos0_;
    h_dspark_pos0_ = owner->h_dspark_pos0_;
    d_dspark_drafts_ = owner->d_dspark_drafts_;
    d_dspark_confs_ = owner->d_dspark_confs_;
    cublas_ = owner->cublas_;
    moe_ = owner->moe_;
    cpu_pool_ = owner->cpu_pool_;
}

bool InklingSession::ensure_shared_scratch(int T) {
    InklingSession* owner = shared_owner_ ? shared_owner_ : this;
    auto broadcast = [&]() {
        for (InklingSession* sib : owner->shared_siblings_) {
            if (sib) sib->propagate_shared_from(owner);
        }
        if (shared_owner_) propagate_shared_from(owner);
    };
    if (T <= owner->scratch_cap_) {
        broadcast();
        return true;
    }
    const int target = std::min(kSubChunk, std::max(T, kBaseScratch));
    model_.invalidate_graphs();
    if (!owner->alloc_shared_scratch(target)) {
        // Shed elastic experts (in 256 MiB steps) until the prompt scratch fits.  prefill_chunk restores the
        // cache with regrow_expert_caches() once the prompt has been read.  Do not stop on lend_vram_for_kv()'s
        // bool: extent-rounded shrinks can free slightly less than the request yet still make progress.
        bool ok = false;
        for (int pass = 0; pass < 2 && !ok; ++pass) {
            for (int step = 0; step < 24; ++step) {
                model_.lend_vram_for_kv(256ull << 20, /*allow_below_min=*/pass != 0);
                if (owner->alloc_shared_scratch(target)) {
                    ok = true;
                    break;
                }
            }
        }
        if (!ok) {
            broadcast();
            return false;
        }
    }
    broadcast();
    return true;
}

model::Result InklingSession::init(InklingSession* shared_owner) {
    shared_owner_ = shared_owner;
    if (shared_owner_) {
        shared_owner_->shared_siblings_.push_back(this);
    }
    if (cudaSetDevice(model_.device_id()) != cudaSuccess) {
        return {model::Status::Error, "inkling2: cudaSetDevice failed in session init"};
    }
    cudaStream_t cu = nullptr;
    if (cudaStreamCreateWithFlags(&cu, cudaStreamNonBlocking) != cudaSuccess) {
        return {model::Status::Error, "inkling2: cudaStreamCreateWithFlags failed"};
    }
    stream_ = cu;

    if (!shared_owner_) {
        cublasHandle_t cb = nullptr;
        if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS || cublasSetStream(cb, cu) != CUBLAS_STATUS_SUCCESS) {
            return {model::Status::Error, "inkling2: cublasCreate/SetStream failed"};
        }
        cublas_ = cb;
    } else {
        cublas_ = shared_owner_->cublas_;
    }

    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        return {model::Status::Error, "inkling2: cudaEventCreate failed"};
    }
    d2h_ev_ = ev;

    if (cudaMalloc(&d_sample_out_, kMaxBatchRows * sizeof(int32_t)) != cudaSuccess ||
        cudaHostAlloc(&h_sample_out_, kMaxBatchRows * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        return {model::Status::Error, "inkling2: sampler output alloc failed"};
    }

    const Inkling2Meta& m = model_.meta();
    const int kv_dim = m.num_key_value_heads * m.head_dim;
    const size_t kv_row_b = static_cast<size_t>(model_.kv_row_bytes(kv_dim));

    // Persistent SWA ring only needs sliding_window_size + kMaxBatchRows (prefill chunks stage into shared
    // d_prefill_swa_k_/v_ of size sliding_window_size + T), halving per-slot VRAM so 16+ concurrent slots fit cleanly.
    swa_ring_size_ = m.sliding_window_size + kMaxBatchRows;
    const size_t swa_one = align_up(static_cast<size_t>(swa_ring_size_) * kv_row_b);
    swa_kv_bytes_ = static_cast<size_t>(m.n_swa_visits) * 2u * swa_one;
    if (swa_kv_bytes_ > 0) {
        if (cudaMalloc(&swa_kv_arena_, swa_kv_bytes_) != cudaSuccess) {
            return {model::Status::Error, "inkling2: SWA KV ring alloc failed"};
        }
        swa_k_.resize(static_cast<size_t>(m.n_swa_visits));
        swa_v_.resize(static_cast<size_t>(m.n_swa_visits));
        for (int i = 0; i < m.n_swa_visits; ++i) {
            swa_k_[static_cast<size_t>(i)] = static_cast<uint8_t*>(swa_kv_arena_) + (2u * i) * swa_one;
            swa_v_[static_cast<size_t>(i)] = static_cast<uint8_t*>(swa_kv_arena_) + (2u * i + 1u) * swa_one;
        }
    }

    // Reserve demand-paged VMM ElasticArrays for all full-attention visits up to max_ctx_.
    full_k_.resize(static_cast<size_t>(m.n_full_visits));
    full_v_.resize(static_cast<size_t>(m.n_full_visits));
    const uint64_t full_va = align_up(static_cast<uint64_t>(max_ctx_) * kv_row_b, 2ull << 20);
    std::string err;
    for (int i = 0; i < m.n_full_visits; ++i) {
        full_k_[static_cast<size_t>(i)] = std::make_unique<core::ElasticArray>();
        full_v_[static_cast<size_t>(i)] = std::make_unique<core::ElasticArray>();
        if (!full_k_[static_cast<size_t>(i)]->open(full_va, err) ||
            !full_v_[static_cast<size_t>(i)]->open(full_va, err)) {
            return {model::Status::Error, "inkling2: full KV VMM open failed: " + err};
        }
    }

    // Per-visit SConv rings (K, V, attn_out, mlp_out) in BF16.
    const int nv = m.num_visits();
    const size_t kv_ring_one = align_up(static_cast<size_t>(kernels::kConvRingCap) * kv_dim * sizeof(uint16_t));
    const size_t hid_ring_one = align_up(static_cast<size_t>(kernels::kConvRingCap) * m.hidden_size * sizeof(uint16_t));
    conv_ring_bytes_ = static_cast<size_t>(nv) * (2u * kv_ring_one + 2u * hid_ring_one);
    if (cudaMalloc(&conv_ring_arena_, conv_ring_bytes_) != cudaSuccess) {
        return {model::Status::Error, "inkling2: SConv ring alloc failed"};
    }
    cudaMemsetAsync(conv_ring_arena_, 0, conv_ring_bytes_, cu);
    k_rings_.resize(static_cast<size_t>(nv));
    v_rings_.resize(static_cast<size_t>(nv));
    a_rings_.resize(static_cast<size_t>(nv));
    m_rings_.resize(static_cast<size_t>(nv));
    size_t off = 0;
    for (int i = 0; i < nv; ++i) {
        k_rings_[static_cast<size_t>(i)] = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(conv_ring_arena_) + off);
        off += kv_ring_one;
        v_rings_[static_cast<size_t>(i)] = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(conv_ring_arena_) + off);
        off += kv_ring_one;
        a_rings_[static_cast<size_t>(i)] = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(conv_ring_arena_) + off);
        off += hid_ring_one;
        m_rings_[static_cast<size_t>(i)] = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(conv_ring_arena_) + off);
        off += hid_ring_one;
    }

    // Per-session DSpark KV caches & Markov f_rnn state (only when DSpark is enabled).
    if (model_.dspark_enabled()) {
        const DsparkWeights& ds = model_.dspark();
        const int ds_kv_dim = ds.num_kv_heads * ds.head_dim;
        dspark_swa_ring_size_ = ds.sliding_window + kMaxBatchRows;
        const size_t ds_swa_one = align_up(static_cast<size_t>(dspark_swa_ring_size_) * ds_kv_dim * sizeof(uint16_t));
        dspark_swa_bytes_ = static_cast<size_t>(ds.n_local_layers) * 2u * ds_swa_one;
        if (dspark_swa_bytes_ > 0) {
            if (cudaMalloc(&dspark_swa_arena_, dspark_swa_bytes_) != cudaSuccess) {
                return {model::Status::Error, "inkling2: DSpark SWA KV ring alloc failed"};
            }
            cudaMemsetAsync(dspark_swa_arena_, 0, dspark_swa_bytes_, cu);
            dspark_swa_k_.resize(static_cast<size_t>(ds.n_local_layers));
            dspark_swa_v_.resize(static_cast<size_t>(ds.n_local_layers));
            for (int i = 0; i < ds.n_local_layers; ++i) {
                dspark_swa_k_[static_cast<size_t>(i)] =
                    reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(dspark_swa_arena_) + (2u * i) * ds_swa_one);
                dspark_swa_v_[static_cast<size_t>(i)] =
                    reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(dspark_swa_arena_) + (2u * i + 1u) * ds_swa_one);
            }
        }
        dspark_full_k_.resize(static_cast<size_t>(ds.n_full_layers));
        dspark_full_v_.resize(static_cast<size_t>(ds.n_full_layers));
        const uint64_t ds_full_va = align_up(static_cast<uint64_t>(max_ctx_) * ds_kv_dim * sizeof(uint16_t), 2ull << 20);
        for (int i = 0; i < ds.n_full_layers; ++i) {
            dspark_full_k_[static_cast<size_t>(i)] = std::make_unique<core::ElasticArray>();
            dspark_full_v_[static_cast<size_t>(i)] = std::make_unique<core::ElasticArray>();
            if (!dspark_full_k_[static_cast<size_t>(i)]->open(ds_full_va, err) ||
                !dspark_full_v_[static_cast<size_t>(i)]->open(ds_full_va, err)) {
                return {model::Status::Error, "inkling2: DSpark full KV VMM open failed: " + err};
            }
        }
        if (cudaMalloc(&d_dspark_frnn_, static_cast<size_t>(ds.hidden_size) * sizeof(float)) != cudaSuccess) {
            return {model::Status::Error, "inkling2: DSpark f_rnn alloc failed"};
        }
    }

    if (!shared_owner_) {
        if (!alloc_shared_scratch(kBaseScratch)) {
            return {model::Status::Error, "inkling2: shared scratch alloc failed"};
        }
        const int n_workers = moengine::kernels::cpu::start_pool_workers(
            model_.pool_workers(), /*affinity_given=*/false, model_.pool_affinity());
        cpu_pool_ = std::make_shared<moengine::kernels::cpu::ExpertPool>(n_workers, model_.pool_affinity());
    } else {
        propagate_shared_from(shared_owner_);
    }

    model_.register_session(this);
    return {};
}

std::vector<model::ModelSession::CardExperts> InklingSession::experts_by_card() const {
    const auto& c4 = model_.nvfp4_cache();
    const auto& c8 = model_.mxfp8_cache();
    const int64_t total = c4.total_experts() + c8.total_experts();
    const int64_t on_card = c4.resident_slots() + c8.resident_slots();
    return {CardExperts{model_.device_id(), on_card, static_cast<uint64_t>(total)}};
}

bool InklingSession::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    total = 0;
    homes.clear();
    routed.clear();
    if (model_.meta().n_nvfp4_layers > 0) {
        return model_.nvfp4_cache().sample_expert_map(total, homes, routed);
    }
    return false;
}

std::string InklingSession::info_words() const {
    const Inkling2Meta& m = model_.meta();
    const uint64_t kv_mib = static_cast<uint64_t>(kv_bytes()) >> 20;
    const uint64_t exp_mib = model_.expert_vram_bytes() >> 20;
    const uint64_t w_mib = model_.weight_bytes() >> 20;
    const uint64_t ram_mib = model_.host_arena_bytes() >> 20;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "arch=inkling2 visits=%d kv=%s vram_w=%lluMiB vram_exp=%lluMiB vram_kv=%lluMiB ram=%lluMiB",
                  m.num_visits(), model_.kv_name(),
                  static_cast<unsigned long long>(w_mib),
                  static_cast<unsigned long long>(exp_mib),
                  static_cast<unsigned long long>(kv_mib),
                  static_cast<unsigned long long>(ram_mib));
    return buf;
}

model::Result InklingSession::set_low_memory(bool low, int64_t& expert_slots) {
    return model_.set_low_memory(low, expert_slots);
}

model::Result InklingSession::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    return model_.set_vram_reserve(mib, expert_slots);
}

}  // namespace moengine::models::inkling2
