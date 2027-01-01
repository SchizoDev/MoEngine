// src/models/nemochonk/session_forward.cpp - NemochonkSession prefill/decode forward loops, doorbell graphs, vision, and sampling.
#include "models/nemochonk/session_internal.hpp"

namespace moengine::models::nemochonk {

void NemochonkSession::capture_dflash2_tap(const BlockWeights& bw, int T, int lane, cudaStream_t cu) {
    if (!model_.dflash2_enabled() || lane < 0) return;
    const int slot = model_.dflash2().tap_slot(bw.spec.block_idx);
    if (slot < 0) return;
    const auto& m = model_.meta();
    const int body = std::min(T, Dflash2Drafter::kTapRows);
    if (body <= 0) return;
    const size_t stream_stride = static_cast<size_t>(m.num_residuals) * static_cast<size_t>(m.dim);
    const float* streams = d_streams_ + static_cast<size_t>(T - body) * stream_stride;
    const int64_t next = static_cast<int64_t>(bw.spec.block_idx) + 1;
    const float* read_logit = next < static_cast<int64_t>(model_.blocks().size())
                                  ? model_.blocks()[static_cast<size_t>(next)].attn_conn.read_logit
                                  : model_.final_read_logit();
    kernels::wide_residual_read(streams, read_logit, d_tap_tmp_, body, m.dim, m.num_residuals, cu, m.residual_in_fp32);
    float* dst = model_.dflash2().taps(lane) + static_cast<size_t>(slot) * static_cast<size_t>(m.dim);
    cudaMemcpy2DAsync(dst, static_cast<size_t>(model_.dflash2().tap_ld()) * sizeof(float), d_tap_tmp_,
                      static_cast<size_t>(m.dim) * sizeof(float), static_cast<size_t>(m.dim) * sizeof(float),
                      static_cast<size_t>(body), cudaMemcpyDeviceToDevice, cu);
}

model::Result NemochonkSession::run_tokens(const int32_t* tokens, int T, int64_t pos, bool need_logits,
                                           bool save_gdp_snaps, const float* emb_rows, int tap_lane) {
    if (T <= 0) return {};
    if (pos < 0 || pos + T > max_ctx_) {
        return {model::Status::Refused, "nemochonk: position exceeds max_context"};
    }
    if (pos == 0) reset_state();

    const auto& m = model_.meta();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    cudaStream_t copy_cu = static_cast<cudaStream_t>(copy_stream_);
    cudaEvent_t copy_ev = static_cast<cudaEvent_t>(copy_event_);
    auto& promo = model_.expert_promo();
    if (promo.promo_pending) {
        cudaStreamWaitEvent(cu, copy_ev, 0);
        promo.promo_pending = false;
    }
    const SteeringGpuTable* steer = steer_active() ? steer_table_ : nullptr;

    const uint16_t* emb_host = model_.tok_embeddings_host();
    const size_t stream_tok_stride = static_cast<size_t>(m.num_residuals) * m.dim;
    if (emb_rows != nullptr) {
        // A picture's encoder rows are FP32 [T][dim] on the host: stage slices and replicate into the residual streams.
        for (int t0 = 0; t0 < T; t0 += kSubChunk) {
            const int st = std::min(kSubChunk, T - t0);
            cudaMemcpyAsync(d_emb_f32_, emb_rows + static_cast<size_t>(t0) * m.dim,
                            static_cast<size_t>(st) * m.dim * sizeof(float), cudaMemcpyHostToDevice, cu);
            kernels::wide_residual_init_f32(d_emb_f32_, d_streams_ + static_cast<size_t>(t0) * stream_tok_stride, st,
                                            m.dim, m.num_residuals, stream_);
        }
    } else if (T <= kMaxSpecWindow) {
        // Decode/MTP windows: one zero-copy gather kernel reads the pinned rows directly from device token ids.
        std::memcpy(h_emb_tok_, tokens, static_cast<size_t>(T) * sizeof(int32_t));
        cudaMemcpyAsync(d_emb_tok_, h_emb_tok_, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice,
                        cu);
        kernels::wide_residual_init_gather(model_.tok_embeddings_device(), d_emb_tok_, d_streams_, T, m.dim,
                                           m.vocab_size, m.num_residuals, stream_);
    } else {
        // Prefill: gather rows into pinned staging on the host, then one DMA per kSubChunk slice (double-buffered).
        int slot = 0;
        for (int t0 = 0; t0 < T; t0 += kSubChunk) {
            int st = std::min(kSubChunk, T - t0);
            cudaEventSynchronize(static_cast<cudaEvent_t>(emb_stage_ev_[slot]));
            uint16_t* stage = h_emb_stage_[slot];
            for (int i = 0; i < st; ++i) {
                int32_t tid = std::clamp(tokens[t0 + i], 0, m.vocab_size - 1);
                std::memcpy(stage + static_cast<size_t>(i) * m.dim, emb_host + static_cast<size_t>(tid) * m.dim,
                            static_cast<size_t>(m.dim) * sizeof(uint16_t));
            }
            cudaMemcpyAsync(d_emb_bf16_, stage, static_cast<size_t>(st) * m.dim * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, cu);
            cudaEventRecord(static_cast<cudaEvent_t>(emb_stage_ev_[slot]), cu);
            kernels::wide_residual_init(d_emb_bf16_, d_streams_ + static_cast<size_t>(t0) * stream_tok_stride, st,
                                        m.dim, m.num_residuals, stream_);
            slot ^= 1;
        }
    }

    const int q_dim = m.gdp_n_qk_heads * m.gdp_qk_head_dim;
    const int k_dim = m.gdp_n_qk_heads * m.gdp_num_householder * m.gdp_qk_head_dim;
    const int v_dim = m.gdp_n_v_heads * m.gdp_num_householder * m.gdp_v_head_dim;
    const int gdp_ch = q_dim + k_dim + v_dim;
    const size_t w1_bytes = static_cast<size_t>(m.expert_w1_bytes());
    const uint64_t layer_bytes = model_.host_expert_layer_bytes();
    const bool use_mx8_grp = (T >= kGroupedMx8MaxChunk) && mx8_grp_ok_;
    if (!use_mx8_grp && T > kGroupedMx8MaxChunk) {
        return {model::Status::Error,
                "nemochonk: chunk T=" + std::to_string(T) + " exceeds kGroupedMx8MaxChunk=" +
                    std::to_string(kGroupedMx8MaxChunk) + " without prefill::mxfp8"};
    }
    // The MMQ prefill path streams misses through the PCIe ring on the GPU. Offloading a capped slice to the CPU pool
    // was slower than the ring: it serialized host quantization of all T rows, full-T partial accumulation, and
    // wait-for-pool stalls per layer. Short prefill chunks (> kMaxSpecWindow) still use the CPU pool for misses, while
    // decode windows (T <= kMaxSpecWindow) populate the VRAM expert cache so the CUDA-graphed doorbell path engages.
    const bool cpu_miss_offload = (T > kMaxSpecWindow) && !use_mx8_grp;
    // Ensure host-KV VRAM staging BEFORE the block loop so any lend_vram_for_kv() expert-cache shrink
    // happens before per-layer h_grp_blobs_ / d_expert_table_ pointers are gathered for the GPU.
    const kernels::DsaHostKvStage* host_stage = kv_on_host_ ? ensure_host_kv_staging() : nullptr;

    std::vector<CpuExpertGroup> cpu_groups;
    std::vector<int32_t> cpu_tokens;
    std::vector<int32_t> cpu_slots;
    std::vector<float> cpu_weights;
    std::vector<CpuExpertGroup> stream_groups;
    std::vector<int32_t> stream_tokens;
    std::vector<int32_t> stream_slots;
    std::vector<float> stream_weights;
    struct MissRef {
        int expert_id;
        int s0;
        int cnt;
    };
    struct Mx8GrpSubBatch {
        int g0, ng, p0, np, max_rows, bounds_off;
    };
    std::vector<MissRef> miss_refs;
    std::vector<Mx8GrpSubBatch> hit_batches;
    std::vector<Mx8GrpSubBatch> ring_batches;
    cpu_groups.reserve(static_cast<size_t>(m.num_experts));
    cpu_tokens.reserve(static_cast<size_t>(T) * m.num_experts_per_tok);
    cpu_slots.reserve(static_cast<size_t>(T) * m.num_experts_per_tok);
    cpu_weights.reserve(static_cast<size_t>(T) * m.num_experts_per_tok);
    stream_groups.reserve(static_cast<size_t>(m.num_experts));
    stream_tokens.reserve(static_cast<size_t>(T) * m.num_experts_per_tok);
    stream_weights.reserve(static_cast<size_t>(T) * m.num_experts_per_tok);
    miss_refs.reserve(static_cast<size_t>(m.num_experts));

    for (const auto& bw : model_.blocks()) {
        const int layer = bw.spec.block_idx;
        const bool steer_layer = steer != nullptr && layer >= 0 && layer < steer->n_layers &&
                                 steer->layer_active[static_cast<size_t>(layer)] != 0;
        int gpu_n_groups = 0;
        int gpu_n_pairs = 0;
        cpu_groups.clear();
        cpu_tokens.clear();
        cpu_slots.clear();
        cpu_weights.clear();
        stream_groups.clear();
        stream_tokens.clear();
        stream_slots.clear();
        stream_weights.clear();
        miss_refs.clear();
        hit_batches.clear();
        ring_batches.clear();

        // 1. Shortcut MoE routing & latent down_proj BEFORE mixer writes (enables full PCIe/CPU overlap!).
        const bool overlap_moe = (bw.spec.ffn == load::FfnKind::Moe && m.shortcut_moe);
        if (overlap_moe) {
            for (int t0 = 0; t0 < T; t0 += kSubChunk) {
                int st = std::min(kSubChunk, T - t0);
                kernels::wide_residual_read_rmsnorm(d_streams_ + static_cast<size_t>(t0) * stream_tok_stride,
                                                    bw.moe.shortcut_read_logit, bw.moe.shortcut_norm,
                                                    d_shortcut_normed_, st, m.dim, m.num_residuals, m.norm_eps,
                                                    stream_, m.residual_in_fp32);
                dense_linear2(d_shortcut_normed_, bw.moe.gate, d_router_logits_, m.num_experts, bw.moe.down_proj,
                           d_latent_in_ + static_cast<size_t>(t0) * m.expert_latent_dim, m.expert_latent_dim, st);
                const auto* xf_moe = model_.xform();
                if (xf_moe != nullptr && (xf_moe->has_moe_route_score_bias() || xf_moe->has_moe_route_post_topk())) [[unlikely]] {
                    MoERouteViewDev rv{};
                    rv.router_logits = d_router_logits_;
                    rv.router_bias = bw.moe.router_biases;
                    rv.d_expert_table = reinterpret_cast<const void* const*>(model_.expert_cache().d_expert_table());
                    rv.moe_idx = bw.spec.moe_idx;
                    rv.topk_ids = d_router_ids_ + static_cast<size_t>(t0) * m.num_experts_per_tok;
                    rv.topk_weights = d_router_w_ + static_cast<size_t>(t0) * m.num_experts_per_tok;
                    rv.n_tokens = st;
                    rv.n_experts = m.num_experts;
                    rv.top_k = m.num_experts_per_tok;
                    rv.routed_scale = m.routed_scale;
                    rv.layer = bw.spec.block_idx;
                    const auto slot = on_side_stream_ ? plugins::StreamSlot::Side : plugins::StreamSlot::Main;
                    if (xf_moe->has_moe_route_score_bias()) {
                        (void) xf_moe->moe_route_score_bias(rv, slot, static_cast<cudaStream_t>(stream_));
                    }
                    kernels::sigmoid_bias_topk_router(d_router_logits_, bw.moe.router_biases,
                                                      rv.topk_ids, rv.topk_weights, st,
                                                      m.num_experts, m.num_experts_per_tok, m.routed_scale, stream_);
                    if (xf_moe->has_moe_route_post_topk()) {
                        (void) xf_moe->moe_route_post_topk(rv, slot, static_cast<cudaStream_t>(stream_));
                    }
                } else {
                    kernels::sigmoid_bias_topk_router(d_router_logits_, bw.moe.router_biases,
                                                      d_router_ids_ + static_cast<size_t>(t0) * m.num_experts_per_tok,
                                                      d_router_w_ + static_cast<size_t>(t0) * m.num_experts_per_tok, st,
                                                      m.num_experts, m.num_experts_per_tok, m.routed_scale, stream_);
                }
            }
            if (!use_mx8_grp) {
                moengine::kernels::mxfp4_act_quantize(
                    d_latent_in_, static_cast<moengine::kernels::Mxfp4ActBlock32*>(d_x_mx8_), T, m.expert_latent_dim,
                    stream_);
            }

            int n_pairs = T * m.num_experts_per_tok;
            cudaMemcpyAsync(h_router_ids_, d_router_ids_, static_cast<size_t>(n_pairs) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, cu);
            cudaMemcpyAsync(h_router_w_, d_router_w_, static_cast<size_t>(n_pairs) * sizeof(float),
                            cudaMemcpyDeviceToHost, cu);
            if (!use_mx8_grp) {
                cudaMemcpyAsync(h_latent_in_, d_latent_in_,
                                static_cast<size_t>(T) * m.expert_latent_dim * sizeof(float), cudaMemcpyDeviceToHost,
                                cu);
            }
            cudaStreamSynchronize(cu);

            // Group pairs by unique expert_id (0..num_experts-1).
            std::fill(exp_counts_.begin(), exp_counts_.end(), 0);
            for (int p = 0; p < n_pairs; ++p) ++exp_counts_[h_router_ids_[p]];
            int off = 0;
            for (int e = 0; e < m.num_experts; ++e) {
                exp_pos_[e] = off;
                off += exp_counts_[e];
            }
            for (int p = 0; p < n_pairs; ++p) {
                int e = h_router_ids_[p];
                int dst = exp_pos_[e]++;
                sorted_tok_[dst] = p / m.num_experts_per_tok;
                sorted_slot_[dst] = p;
                sorted_w_[dst] = h_router_w_[p];
            }

            // Partition into GPU VRAM hits vs RAM misses.
            // On MMQ prefill, sort active experts by token count descending when warming empty cache slots
            // so the hottest experts populate VRAM instead of arbitrary low expert IDs 0..N, then keep
            // miss_refs sorted by expert_id ascending so contiguous host runs coalesce into single H2D DMAs.
            int run = 0;
            int total_miss_pairs = 0;
            h_grp_offsets_[0] = 0;
            std::vector<MissRef> active_exps;
            active_exps.reserve(static_cast<size_t>(m.num_experts));
            for (int e = 0; e < m.num_experts; ++e) {
                int cnt = exp_counts_[e];
                if (cnt == 0) continue;
                active_exps.push_back({e, run, cnt});
                run += cnt;
            }
            if (use_mx8_grp && active_exps.size() > 1) {
                std::sort(active_exps.begin(), active_exps.end(), [](const MissRef& a, const MissRef& b) {
                    return a.cnt != b.cnt ? a.cnt > b.cnt : a.expert_id < b.expert_id;
                });
            }
            for (const auto& ae : active_exps) {
                const int e = ae.expert_id;
                const int s0 = ae.s0;
                const int cnt = ae.cnt;
                const void* vram_ptr = nullptr;
                if (cpu_miss_offload) {
                    vram_ptr = model_.expert_cache().peek(bw.spec.moe_idx, e, /*count_stats=*/false);
                } else if (use_mx8_grp) {
                    // MMQ prefill warms empty cache slots only and streams misses through the PCIe ring, so it never
                    // evicts live slots of the current layer (aliasing) or thrashes warm decode experts.
                    vram_ptr = model_.expert_cache().fetch(bw.spec.moe_idx, e, model_.host_expert_arena(), layer_bytes,
                                                           copy_stream_, true, 0x7fffffff, bw.spec.moe_idx, false);
                } else {
                    vram_ptr = model_.expert_cache().fetch(bw.spec.moe_idx, e, model_.host_expert_arena(), layer_bytes,
                                                           copy_stream_, true, 0x7fffffff, bw.spec.moe_idx, true);
                }
                if (vram_ptr) {
                    h_grp_blobs_[gpu_n_groups] = vram_ptr;
                    h_grp_w2_blobs_[gpu_n_groups] = static_cast<const uint8_t*>(vram_ptr) + w1_bytes;
                    for (int i = 0; i < cnt; ++i) {
                        h_grp_tokens_[gpu_n_pairs + i] = sorted_tok_[s0 + i];
                        h_grp_slots_[gpu_n_pairs + i] = sorted_slot_[s0 + i];
                        h_grp_weights_[gpu_n_pairs + i] = sorted_w_[s0 + i];
                    }
                    gpu_n_pairs += cnt;
                    ++gpu_n_groups;
                    h_grp_offsets_[gpu_n_groups] = gpu_n_pairs;
                } else {
                    miss_refs.push_back({e, s0, cnt});
                    total_miss_pairs += cnt;
                }
            }
            if (use_mx8_grp && miss_refs.size() > 1) {
                std::sort(miss_refs.begin(), miss_refs.end(),
                          [](const MissRef& a, const MissRef& b) { return a.expert_id < b.expert_id; });
            }

            if (!miss_refs.empty()) {
                if (use_mx8_grp) {
                    for (const auto& mr : miss_refs) {
                        const int start = static_cast<int>(stream_tokens.size());
                        for (int i = 0; i < mr.cnt; ++i) {
                            stream_tokens.push_back(sorted_tok_[mr.s0 + i]);
                            stream_slots.push_back(sorted_slot_[mr.s0 + i]);
                            stream_weights.push_back(sorted_w_[mr.s0 + i]);
                        }
                        // A single expert can own more than kMx8GrpMaxRows pairs on long prompts; split its contiguous
                        // token range so every ring/MMQ sub-batch stays inside the kMx8GrpMaxRows-row workspaces.
                        for (int off = 0; off < mr.cnt; off += kMx8GrpMaxRows) {
                            const int piece = std::min(kMx8GrpMaxRows, mr.cnt - off);
                            stream_groups.push_back({mr.expert_id, start + off, start + off + piece});
                        }
                    }
                } else {
                    for (const auto& mr : miss_refs) {
                        int cp0 = static_cast<int>(cpu_tokens.size());
                        for (int i = 0; i < mr.cnt; ++i) {
                            cpu_tokens.push_back(sorted_tok_[mr.s0 + i]);
                            cpu_slots.push_back(sorted_slot_[mr.s0 + i]);
                            cpu_weights.push_back(sorted_w_[mr.s0 + i]);
                        }
                        cpu_groups.push_back({mr.expert_id, cp0, static_cast<int>(cpu_tokens.size())});
                    }
                }
            }

            if (gpu_n_groups > 0) {
                cudaMemcpyAsync(d_grp_blobs_, h_grp_blobs_, static_cast<size_t>(gpu_n_groups) * sizeof(void*),
                                cudaMemcpyHostToDevice, copy_cu);
                if (use_mx8_grp) {
                    cudaMemcpyAsync(d_grp_w2_blobs_, h_grp_w2_blobs_,
                                    static_cast<size_t>(gpu_n_groups) * sizeof(void*), cudaMemcpyHostToDevice, copy_cu);
                    // Build MMQ hit sub-batches (each <= kMx8GrpMaxRows pairs) with 0-based relative bounds. Long
                    // prompts can route more than kMx8GrpMaxRows pairs to one expert: split that group into chunks,
                    // each one its own ng=1 batch reusing the expert's pointer entry.
                    int boff = 0;
                    int g = 0;
                    while (g < gpu_n_groups) {
                        const int cnt0 = h_grp_offsets_[g + 1] - h_grp_offsets_[g];
                        if (cnt0 > kMx8GrpMaxRows) {
                            const int p0 = h_grp_offsets_[g];
                            for (int off = 0; off < cnt0; off += kMx8GrpMaxRows) {
                                const int piece = std::min(kMx8GrpMaxRows, cnt0 - off);
                                h_mx8_grp_bounds_[boff] = 0;
                                h_mx8_grp_bounds_[boff + 1] = piece;
                                hit_batches.push_back({g, 1, p0 + off, piece, piece, boff});
                                boff += 2;
                            }
                            ++g;
                            continue;
                        }
                        const int g0 = g;
                        const int p0 = h_grp_offsets_[g0];
                        int np = 0;
                        int maxr = 0;
                        h_mx8_grp_bounds_[boff] = 0;
                        while (g < gpu_n_groups) {
                            const int cnt = h_grp_offsets_[g + 1] - h_grp_offsets_[g];
                            if (cnt > kMx8GrpMaxRows) break;
                            if (np + cnt > kMx8GrpMaxRows) break;
                            np += cnt;
                            maxr = std::max(maxr, cnt);
                            ++g;
                            h_mx8_grp_bounds_[boff + (g - g0)] = np;
                        }
                        hit_batches.push_back({g0, g - g0, p0, np, maxr, boff});
                        boff += (g - g0) + 1;
                    }
                    cudaMemcpyAsync(d_mx8_grp_bounds_, h_mx8_grp_bounds_, static_cast<size_t>(boff) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, copy_cu);
                } else {
                    cudaMemcpyAsync(d_grp_offsets_, h_grp_offsets_,
                                    static_cast<size_t>(gpu_n_groups + 1) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                    copy_cu);
                }
                cudaMemcpyAsync(d_grp_tokens_, h_grp_tokens_, static_cast<size_t>(gpu_n_pairs) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, copy_cu);
                cudaMemcpyAsync(d_grp_slots_, h_grp_slots_, static_cast<size_t>(gpu_n_pairs) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, copy_cu);
                cudaMemcpyAsync(d_grp_weights_, h_grp_weights_, static_cast<size_t>(gpu_n_pairs) * sizeof(float),
                                cudaMemcpyHostToDevice, copy_cu);
            }
            cudaEventRecord(copy_ev, copy_cu);

            // Launch persistent CPU worker pool RIGHT NOW so RAM-resident experts run in parallel with
            // the GPU GDP/DSA mixer + shared expert + GPU VRAM-hit experts!
            if (!cpu_groups.empty()) {
                const uint8_t* layer_base =
                    model_.host_expert_arena() + static_cast<uint64_t>(bw.spec.moe_idx) * layer_bytes;
                cpu_pool_->start(layer_base, m.expert_blob_bytes(), w1_bytes, m.squared_relu_clamp, h_latent_in_, T,
                                 cpu_groups.data(), static_cast<int>(cpu_groups.size()), cpu_tokens.data(),
                                 cpu_weights.data(), cpu_slots.data(), m.num_experts_per_tok, h_cpu_latent_, true);
            }
        }

        // Plan the routed experts' ring batches and, on the MMQ prefill path, start them on moe_stream_ before the
        // mixer so expert PCIe staging + compute overlap the GDP/DSA mixer and shared expert.
        const bool moe_block = (bw.spec.ffn == load::FfnKind::Moe);
        const uint8_t* moe_layer_base =
            moe_block ? model_.host_expert_arena() + static_cast<uint64_t>(bw.spec.moe_idx) * layer_bytes : nullptr;
        const uint64_t moe_blob_bytes = m.expert_blob_bytes();
        const bool concurrent_moe = moe_block && overlap_moe && use_mx8_grp;
        cudaStream_t mcu = concurrent_moe ? static_cast<cudaStream_t>(moe_stream_) : cu;
        if (moe_block && overlap_moe) {
            int g = 0;
            const int n_sg = static_cast<int>(stream_groups.size());
            while (g < n_sg) {
                int g0 = g;
                int np = 0;
                int maxr = 0;
                while (g < n_sg && (g - g0) < kRingBatchSize) {
                    int cnt = stream_groups[g].p1 - stream_groups[g].p0;
                    if (np > 0 && np + cnt > kMx8GrpMaxRows) break;
                    np += cnt;
                    maxr = std::max(maxr, cnt);
                    ++g;
                }
                ring_batches.push_back({g0, g - g0, 0, np, maxr, 0});
            }
        }
        auto enqueue_ring_batch = [&](int bi) {
            int slot = bi & 1;
            if (bi >= 2) {
                cudaEventSynchronize(static_cast<cudaEvent_t>(ring_copy_ev_[slot]));
                cudaStreamWaitEvent(copy_cu, static_cast<cudaEvent_t>(ring_comp_ev_[slot]), 0);
            }
            const Mx8GrpSubBatch& rb = ring_batches[bi];
            int np = 0;
            h_ring_offsets_[slot][0] = 0;
            for (int k = 0; k < rb.ng;) {
                const CpuExpertGroup& sg = stream_groups[rb.g0 + k];
                int run = 1;
                while (k + run < rb.ng &&
                       stream_groups[rb.g0 + k + run].expert_id == sg.expert_id + run) {
                    ++run;
                }
                uint8_t* dst0 = d_stream_ring_ + static_cast<size_t>(slot * kRingBatchSize + k) * moe_blob_bytes;
                const uint8_t* src0 = moe_layer_base + static_cast<uint64_t>(sg.expert_id) * moe_blob_bytes;
                cudaMemcpyAsync(dst0, src0, static_cast<size_t>(run) * moe_blob_bytes, cudaMemcpyHostToDevice, copy_cu);
                for (int j = 0; j < run; ++j) {
                    const CpuExpertGroup& eg = stream_groups[rb.g0 + k + j];
                    uint8_t* dst_blob =
                        d_stream_ring_ + static_cast<size_t>(slot * kRingBatchSize + k + j) * moe_blob_bytes;
                    h_ring_blobs_[slot][k + j] = dst_blob;
                    h_ring_w2_blobs_[slot][k + j] = dst_blob + w1_bytes;
                    const int cnt = eg.p1 - eg.p0;
                    for (int i = 0; i < cnt; ++i) {
                        h_ring_tokens_[slot][np + i] = stream_tokens[eg.p0 + i];
                        h_ring_slots_[slot][np + i] = stream_slots[eg.p0 + i];
                        h_ring_weights_[slot][np + i] = stream_weights[eg.p0 + i];
                    }
                    np += cnt;
                    h_ring_offsets_[slot][k + j + 1] = np;
                }
                k += run;
            }
            cudaMemcpyAsync(d_ring_blobs_[slot], h_ring_blobs_[slot], static_cast<size_t>(rb.ng) * sizeof(void*),
                            cudaMemcpyHostToDevice, copy_cu);
            cudaMemcpyAsync(d_ring_w2_blobs_[slot], h_ring_w2_blobs_[slot], static_cast<size_t>(rb.ng) * sizeof(void*),
                            cudaMemcpyHostToDevice, copy_cu);
            cudaMemcpyAsync(d_ring_offsets_[slot], h_ring_offsets_[slot],
                            static_cast<size_t>(rb.ng + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, copy_cu);
            cudaMemcpyAsync(d_ring_tokens_[slot], h_ring_tokens_[slot], static_cast<size_t>(np) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, copy_cu);
            cudaMemcpyAsync(d_ring_slots_[slot], h_ring_slots_[slot], static_cast<size_t>(np) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, copy_cu);
            cudaMemcpyAsync(d_ring_weights_[slot], h_ring_weights_[slot], static_cast<size_t>(np) * sizeof(float),
                            cudaMemcpyHostToDevice, copy_cu);
            cudaEventRecord(static_cast<cudaEvent_t>(ring_copy_ev_[slot]), copy_cu);
        };
        bool moe_prestarted = false;
        if (concurrent_moe) {
            cudaMemsetAsync(d_latent_out_, 0, static_cast<size_t>(T) * m.expert_latent_dim * sizeof(float), mcu);
            cudaStreamWaitEvent(mcu, copy_ev, 0);
            if (!ring_batches.empty()) enqueue_ring_batch(0);
            if (gpu_n_groups > 0) {
                std::string mmq_err;
                for (const auto& hb : hit_batches) {
                    if (!run_moe_mx8_batch(d_grp_blobs_ + hb.g0, d_grp_w2_blobs_ + hb.g0, d_mx8_grp_bounds_ + hb.bounds_off,
                                           d_grp_tokens_ + hb.p0, d_grp_slots_ + hb.p0, hb.ng, hb.np, hb.max_rows,
                                           mcu, mmq_err)) {
                        if (!cpu_groups.empty() && cpu_pool_) cpu_pool_->wait(h_cpu_latent_);
                        cudaStreamSynchronize(mcu);
                        cudaStreamSynchronize(copy_cu);
                        cudaStreamSynchronize(cu);
                        return {model::Status::Error, mmq_err};
                    }
                }
            }
            moe_prestarted = true;
        }

        // 2. Mixer: GDP or DSA + residual write in kSubChunk slices (single pass for T <= 512!).
        for (int t0 = 0; t0 < T; t0 += kSubChunk) {
            int st = std::min(kSubChunk, T - t0);
            float* s_ptr = d_streams_ + static_cast<size_t>(t0) * stream_tok_stride;
            kernels::wide_residual_read_rmsnorm(s_ptr, bw.attn_conn.read_logit, bw.attn_norm, d_normed_, st, m.dim,
                                                m.num_residuals, m.norm_eps, stream_, m.residual_in_fp32);
            if (bw.spec.mixer == load::MixerKind::Gdp) {
                dense_linear3(d_normed_, bw.gdp.wq, d_gdp_qkv_in_, gdp_ch, bw.gdp.wk, d_gdp_qkv_in_ + q_dim, gdp_ch,
                           bw.gdp.wv, d_gdp_qkv_in_ + q_dim + k_dim, gdp_ch, st);
                dense_linear_packed(d_normed_, bw.gdp.wo_gate, d_gdp_gate_, st);
                bf16_tiny_linear(d_normed_, bw.gdp.w_decay, d_gdp_decay_, st, m.dim, m.gdp_n_v_heads, stream_);
                bf16_tiny_linear(d_normed_, bw.gdp.w_beta, d_gdp_beta_, st, m.dim,
                                 m.gdp_n_v_heads * m.gdp_num_householder, stream_);

                const int gdp_idx = bw.spec.gdp_idx;
                float* conv_st = gdp_conv_state_ + static_cast<size_t>(gdp_idx) * gdp_ch * (m.gdp_conv_kernel - 1);
                const size_t ssm_layer_elems =
                    static_cast<size_t>(m.gdp_n_v_heads) * m.gdp_v_head_dim * m.gdp_qk_head_dim;
                float* ssm_st = gdp_ssm_state_ + static_cast<size_t>(gdp_idx) * ssm_layer_elems;
                const bool replay_window = save_gdp_snaps && T >= 1 && T <= kMaxSpecWindow && gdp_rec_in_ &&
                                           gdp_rec_decay_ && gdp_rec_beta_ && gdp_ssm_win_;
                const bool gdp_fused = !replay_window && st >= 16 && d_gdp_prep_ != nullptr &&
                                       m.gdp_qk_head_dim == 128 && m.gdp_v_head_dim == 64 &&
                                       m.gdp_num_householder >= 1 && m.gdp_num_householder <= 4 &&
                                       m.gdp_conv_kernel >= 2 && m.gdp_conv_kernel <= 9 && (gdp_ch % 128) == 0;
                if (gdp_fused) {
                    const int ab_stride = kernels::gdp_prompt_ab_stride(m.gdp_n_v_heads, m.gdp_num_householder);
                    kernels::gdp_conv_prep(d_gdp_qkv_in_, bw.gdp.conv_w, conv_st, d_gdp_decay_, d_gdp_beta_,
                                           bw.gdp.a_log, bw.gdp.dt_bias, d_gdp_qkv_out_, d_gdp_prep_, ab_stride, st,
                                           m.gdp_n_v_heads, m.gdp_qk_head_dim, m.gdp_v_head_dim,
                                           m.gdp_num_householder, m.gdp_conv_kernel, stream_,
                                           model_.bf16_conv_state());
                    kernels::gdp_gram(d_gdp_qkv_out_, d_gdp_prep_, ab_stride, st, m.gdp_n_v_heads,
                                      m.gdp_v_head_dim, m.gdp_num_householder, stream_);
                    kernels::gdp_scan_prompt(d_gdp_qkv_out_, d_gdp_prep_, ab_stride, ssm_st, d_gdp_y_, st,
                                             m.gdp_n_v_heads, m.gdp_v_head_dim, m.gdp_num_householder, stream_);
                } else {
                    const float* gdp_prep = nullptr;
                    float* ssm_out = nullptr;
                    if (replay_window) {
                        float* rec_in = gdp_rec_in_ + (static_cast<size_t>(gdp_idx) * kMaxSpecWindow + t0) * gdp_ch;
                        float* rec_dec = gdp_rec_decay_ +
                                         (static_cast<size_t>(gdp_idx) * kMaxSpecWindow + t0) * m.gdp_n_v_heads;
                        float* rec_beta = gdp_rec_beta_ +
                                          (static_cast<size_t>(gdp_idx) * kMaxSpecWindow + t0) * m.gdp_n_v_heads *
                                              m.gdp_num_householder;
                        cudaStream_t cu = static_cast<cudaStream_t>(stream_);
                        cudaMemcpyAsync(rec_dec, d_gdp_decay_ + static_cast<size_t>(t0) * m.gdp_n_v_heads,
                                        static_cast<size_t>(st) * m.gdp_n_v_heads * sizeof(float),
                                        cudaMemcpyDeviceToDevice, cu);
                        cudaMemcpyAsync(rec_beta,
                                        d_gdp_beta_ + static_cast<size_t>(t0) * m.gdp_n_v_heads * m.gdp_num_householder,
                                        static_cast<size_t>(st) * m.gdp_n_v_heads * m.gdp_num_householder * sizeof(float),
                                        cudaMemcpyDeviceToDevice, cu);
                        kernels::gdp_conv1d_silu_record(conv_st, d_gdp_qkv_in_, bw.gdp.conv_w, d_gdp_qkv_out_, rec_in,
                                                        st, gdp_ch, m.gdp_conv_kernel, stream_,
                                                        model_.bf16_conv_state());
                        if (m.gdp_qk_head_dim == 128 && m.gdp_num_householder <= 4 && d_gdp_prep_) {
                            kernels::gdp_prep(d_gdp_qkv_out_, d_gdp_decay_, d_gdp_beta_, bw.gdp.a_log, bw.gdp.dt_bias,
                                              d_gdp_prep_, st, m.gdp_n_v_heads, m.gdp_qk_head_dim, m.gdp_v_head_dim,
                                              m.gdp_num_householder, stream_);
                            gdp_prep = d_gdp_prep_;
                        }
                        ssm_out = gdp_ssm_win_ + static_cast<size_t>(gdp_idx) * ssm_layer_elems;
                        if (shared_owner_ != nullptr) shared_owner_->gdp_ssm_win_owner_ = this;
                    } else {
                        kernels::gdp_conv1d_silu(conv_st, d_gdp_qkv_in_, bw.gdp.conv_w, d_gdp_qkv_out_, st, gdp_ch,
                                                 m.gdp_conv_kernel, stream_, nullptr, 0, model_.bf16_conv_state());
                        if (st >= 16 && m.gdp_qk_head_dim == 128 && m.gdp_num_householder <= 4 && d_gdp_prep_) {
                            kernels::gdp_prep(d_gdp_qkv_out_, d_gdp_decay_, d_gdp_beta_, bw.gdp.a_log, bw.gdp.dt_bias,
                                              d_gdp_prep_, st, m.gdp_n_v_heads, m.gdp_qk_head_dim, m.gdp_v_head_dim,
                                              m.gdp_num_householder, stream_);
                            gdp_prep = d_gdp_prep_;
                        }
                    }
                    kernels::gdp_recurrence(ssm_st, d_gdp_qkv_out_, d_gdp_decay_, d_gdp_beta_, bw.gdp.a_log,
                                            bw.gdp.dt_bias, d_gdp_y_, st, m.gdp_n_v_heads, m.gdp_qk_head_dim,
                                            m.gdp_v_head_dim, m.gdp_num_householder, stream_, nullptr, 0, gdp_prep,
                                            ssm_out);
                }
                kernels::gdp_gated_rmsnorm(d_gdp_y_, d_gdp_gate_, bw.gdp.o_norm, d_gdp_ynorm_, st, m.gdp_n_v_heads,
                                           m.gdp_v_head_dim, m.norm_eps, stream_);
                dense_linear(d_gdp_ynorm_, bw.gdp.wo, d_mixer_out_, st);
            } else {
                dense_linear3(d_normed_, bw.dsa.wq, d_dsa_q_, m.n_heads * m.head_dim, bw.dsa.wk, d_dsa_k_, m.head_dim,
                           bw.dsa.wv, d_dsa_v_, m.head_dim, st);
                uint8_t* idx_k_cache = dsa_idx_k_arrays_[static_cast<size_t>(bw.spec.dsa_idx)].data();
                if (bw.spec.has_indexer) {
                    dense_linear_packed(d_normed_, bw.dsa.idx_wk, d_idx_k_, st);
                    indexer_layernorm(d_normed_, bw.dsa.idx_q_norm_w, bw.dsa.idx_q_norm_b, st,
                                      m.dim, m.dsa_norm_eps, d_idx_q_in_, stream_);
                    dense_linear(d_idx_q_in_, bw.dsa.idx_wq, d_idx_q_, st);
                    indexer_layernorm(d_idx_k_, bw.dsa.idx_k_norm_w, bw.dsa.idx_k_norm_b, st,
                                      m.dsa_head_dim, m.dsa_norm_eps, d_idx_k_norm_, stream_);
                    bf16_tiny_linear(d_normed_, bw.dsa.idx_w_proj, d_idx_w_, st, m.dim, m.dsa_n_heads, stream_);
                    const auto main_idx_fmt = model_.main_idx_bf16() ? kernels::IdxFmt::Bf16 : kernels::IdxFmt::Fp8;
                    kernels::dsa_indexer_append_and_topk(d_idx_q_, d_idx_k_norm_, d_idx_w_, idx_k_cache, d_idx_scores_,
                                                         d_dsa_sel_,
                                                         d_topk_idx_, d_topk_cnt_, st, static_cast<int>(pos + t0),
                                                         static_cast<int>(max_ctx_), m.dsa_n_heads, m.dsa_head_dim,
                                                         m.dsa_topk, stream_, main_idx_fmt, m.dsa_idx_q_amax_floor,
                                                         m.dsa_idx_k_amax_floor);
                }
                uint8_t* kv_cache = dsa_kv_data(bw.spec.dsa_idx);
                const auto main_kv_fmt = model_.main_kv_bf16() ? kernels::KvFmt::Bf16 : kernels::KvFmt::Fp8;
                kernels::dsa_sparse_mqa(d_dsa_q_, d_dsa_k_, d_dsa_v_, kv_cache, main_kv_fmt, d_topk_idx_,
                                        d_topk_cnt_, d_dsa_out_, d_dsa_mqa_scratch_, st,
                                        static_cast<int>(pos + t0), static_cast<int>(max_ctx_), m.n_heads,
                                        m.head_dim, m.dsa_topk, stream_, m.dsa_fp8_kv_scale_floor, host_stage);
                dense_linear(d_dsa_out_, bw.dsa.wo, d_mixer_out_, st);
            }
            if (steer_layer) {
                kernels::steer_apply_rows(d_mixer_out_, st, m.dim, layer, nullptr, slot_id_, model_.d_slot_mods(),
                                          NemochonkModel::kMaxSteerSlots, model_.d_steer_bases(),
                                          NemochonkModel::kMaxSteerSets, stream_);
            }
            kernels::wide_residual_write(s_ptr, d_mixer_out_, nullptr, bw.attn_conn.write_logit,
                                         bw.attn_conn.retention_logit, m.wide_max_forget, st, m.dim, m.num_residuals,
                                         stream_);
        }


        // 3. Optional FFN (Dense or Shortcut Latent MoE).
        if (bw.spec.ffn != load::FfnKind::None) {
            if (bw.spec.ffn == load::FfnKind::Dense) {
                for (int t0 = 0; t0 < T; t0 += kSubChunk) {
                    int st = std::min(kSubChunk, T - t0);
                    float* s_ptr = d_streams_ + static_cast<size_t>(t0) * stream_tok_stride;
                    kernels::wide_residual_read_rmsnorm(s_ptr, bw.ffn_conn.read_logit, bw.ffn_norm, d_normed_, st,
                                                        m.dim, m.num_residuals, m.norm_eps, stream_,
                                                        m.residual_in_fp32);
                    dense_linear(d_normed_, bw.dense.w1, d_dense_h_, st);
                    kernels::clamped_relu2_inplace(d_dense_h_, static_cast<int64_t>(st) * m.hidden_dim,
                                                   m.squared_relu_clamp, stream_);
                    dense_linear(d_dense_h_, bw.dense.w2, d_ffn_out_, st);
                    if (steer_layer) {
                        kernels::steer_apply_rows(d_ffn_out_, st, m.dim, layer, nullptr, slot_id_, model_.d_slot_mods(),
                                                  NemochonkModel::kMaxSteerSlots, model_.d_steer_bases(),
                                                  NemochonkModel::kMaxSteerSets, stream_);
                    }
                    kernels::wide_residual_write(s_ptr, d_ffn_out_, nullptr, bw.ffn_conn.write_logit,
                                                 bw.ffn_conn.retention_logit, m.wide_max_forget, st, m.dim,
                                                 m.num_residuals, stream_);
                }
            } else {
                const int shared_h = m.expert_hidden_dim * m.num_shared_experts;
                const bool shared_before_moe = (T <= kSubChunk);
                if (shared_before_moe) {
                    kernels::wide_residual_read_rmsnorm(d_streams_, bw.ffn_conn.read_logit, bw.ffn_norm, d_normed_, T,
                                                        m.dim, m.num_residuals, m.norm_eps, stream_,
                                                        m.residual_in_fp32);
                    dense_linear(d_normed_, bw.moe.shared_w1, d_dense_h_, T);
                    kernels::clamped_relu2_inplace(d_dense_h_, static_cast<int64_t>(T) * shared_h,
                                                   m.squared_relu_clamp, stream_);
                    dense_linear(d_dense_h_, bw.moe.shared_w2, d_shared_out_, T);
                }
                if (moe_block && overlap_moe) {
                    if (!moe_prestarted) {
                        cudaMemsetAsync(d_latent_out_, 0,
                                        static_cast<size_t>(T) * m.expert_latent_dim * sizeof(float), mcu);
                        if (!use_mx8_grp) {
                            cudaMemsetAsync(d_prefill_slots_, 0,
                                            static_cast<size_t>(T) * m.num_experts_per_tok *
                                                m.expert_latent_dim * sizeof(float),
                                            mcu);
                        }
                        if (concurrent_moe) cudaStreamWaitEvent(mcu, copy_ev, 0);
                        else cudaStreamWaitEvent(cu, copy_ev, 0);
                        if (!ring_batches.empty()) enqueue_ring_batch(0);
                        if (gpu_n_groups > 0) {
                            if (use_mx8_grp) {
                                std::string mmq_err;
                                for (const auto& hb : hit_batches) {
                                    if (!run_moe_mx8_batch(d_grp_blobs_ + hb.g0, d_grp_w2_blobs_ + hb.g0,
                                                           d_mx8_grp_bounds_ + hb.bounds_off, d_grp_tokens_ + hb.p0,
                                                           d_grp_slots_ + hb.p0, hb.ng, hb.np, hb.max_rows, mcu,
                                                           mmq_err)) {
                                        if (!cpu_groups.empty() && cpu_pool_) cpu_pool_->wait(h_cpu_latent_);
                                        cudaStreamSynchronize(mcu);
                                        cudaStreamSynchronize(copy_cu);
                                        cudaStreamSynchronize(cu);
                                        return {model::Status::Error, mmq_err};
                                    }
                                }
                            } else {
                                auto* x_act = static_cast<const moengine::kernels::Mxfp4ActBlock32*>(d_x_mx8_);
                                auto* h_fp32 = static_cast<float*>(d_h_mx8_);
                                moengine::kernels::mxfp4_expert_w1_grouped_fp32(
                                    x_act, d_grp_blobs_, d_grp_offsets_, d_grp_tokens_, h_fp32, m.expert_latent_dim,
                                    m.expert_hidden_dim, m.squared_relu_clamp, gpu_n_groups, nullptr, stream_,
                                    d_w2_nz_mask_);
                                moengine::kernels::mxfp4_expert_w2_colmajor_sparse(
                                    h_fp32, d_grp_blobs_, d_grp_offsets_, d_grp_tokens_, d_grp_weights_, d_latent_out_,
                                    m.expert_latent_dim, m.expert_hidden_dim, gpu_n_groups, nullptr, d_grp_slots_,
                                    d_prefill_slots_, stream_, d_w2_nz_mask_);
                            }
                        }
                        moe_prestarted = true;
                    }
                    const int n_stream_batches = static_cast<int>(ring_batches.size());
                    for (int bi = 0; bi < n_stream_batches; ++bi) {
                        if (bi + 1 < n_stream_batches) enqueue_ring_batch(bi + 1);
                        int slot = bi & 1;
                        const Mx8GrpSubBatch& rb = ring_batches[bi];
                        cudaStreamWaitEvent(mcu, static_cast<cudaEvent_t>(ring_copy_ev_[slot]), 0);
                        std::string mmq_err;
                        if (!run_moe_mx8_batch(d_ring_blobs_[slot], d_ring_w2_blobs_[slot], d_ring_offsets_[slot],
                                               d_ring_tokens_[slot], d_ring_slots_[slot], rb.ng, rb.np, rb.max_rows,
                                               mcu, mmq_err)) {
                            if (!cpu_groups.empty() && cpu_pool_) cpu_pool_->wait(h_cpu_latent_);
                            cudaStreamSynchronize(mcu);
                            cudaStreamSynchronize(copy_cu);
                            cudaStreamSynchronize(cu);
                            return {model::Status::Error, mmq_err};
                        }
                        cudaEventRecord(static_cast<cudaEvent_t>(ring_comp_ev_[slot]), mcu);
                    }
                } else {
                    cudaMemsetAsync(d_latent_out_, 0, static_cast<size_t>(T) * m.expert_latent_dim * sizeof(float),
                                    cu);
                    if (!use_mx8_grp) {
                        cudaMemsetAsync(d_prefill_slots_, 0,
                                        static_cast<size_t>(T) * m.num_experts_per_tok * m.expert_latent_dim *
                                            sizeof(float),
                                        cu);
                    }
                }
                if (concurrent_moe) {
                    cudaEventRecord(static_cast<cudaEvent_t>(moe_done_event_), mcu);
                    cudaStreamWaitEvent(cu, static_cast<cudaEvent_t>(moe_done_event_), 0);
                }
                // Join the overlapped CPU worker pool and scatter unweighted per-slot rows into the same slot buffer
                // as GPU hits so latent_combine_slots_norm sums every slot 0..k-1 in identical FMA order.
                const bool has_cpu_latent = !cpu_groups.empty();
                if (has_cpu_latent) {
                    cpu_pool_->wait_only();
                    const int cpu_n_pairs = static_cast<int>(cpu_slots.size());
                    std::memcpy(h_ring_slots_[0], cpu_slots.data(),
                                static_cast<size_t>(cpu_n_pairs) * sizeof(int32_t));
                    cudaMemcpyAsync(d_latent_cpu_, h_cpu_latent_,
                                    static_cast<size_t>(cpu_n_pairs) * m.expert_latent_dim * sizeof(float),
                                    cudaMemcpyHostToDevice, cu);
                    cudaMemcpyAsync(d_ring_slots_[0], h_ring_slots_[0],
                                    static_cast<size_t>(cpu_n_pairs) * sizeof(int32_t), cudaMemcpyHostToDevice, cu);
                    kernels::scatter_rows_to_slots(d_latent_cpu_, d_ring_slots_[0],
                                                   d_prefill_slots_, cpu_n_pairs,
                                                   m.expert_latent_dim, stream_);
                }

                for (int t0 = 0; t0 < T; t0 += kSubChunk) {
                    int st = std::min(kSubChunk, T - t0);
                    float* s_ptr = d_streams_ + static_cast<size_t>(t0) * stream_tok_stride;
                    if (!shared_before_moe) {
                        kernels::wide_residual_read_rmsnorm(s_ptr, bw.ffn_conn.read_logit, bw.ffn_norm, d_normed_, st,
                                                            m.dim, m.num_residuals, m.norm_eps, stream_,
                                                            m.residual_in_fp32);
                        dense_linear(d_normed_, bw.moe.shared_w1, d_dense_h_, st);
                        kernels::clamped_relu2_inplace(d_dense_h_, static_cast<int64_t>(st) * shared_h,
                                                       m.squared_relu_clamp, stream_);
                        dense_linear(d_dense_h_, bw.moe.shared_w2, d_shared_out_, st);
                    }
                    kernels::latent_combine_slots_norm(
                        d_prefill_slots_ + static_cast<size_t>(t0) * m.num_experts_per_tok *
                                               m.expert_latent_dim,
                        d_router_w_ + static_cast<size_t>(t0) * m.num_experts_per_tok, nullptr,
                        bw.moe.routed_norm, st, m.expert_latent_dim, m.num_experts_per_tok, m.norm_eps,
                        d_latent_norm_, stream_);
                    dense_linear(d_latent_norm_, bw.moe.up_proj, d_ffn_out_, st);
                    if (steer_layer) {
                        moengine::kernels::add_scaled(d_ffn_out_, d_shared_out_, nullptr,
                                                    static_cast<int64_t>(st) * m.dim, stream_);
                        kernels::steer_apply_rows(d_ffn_out_, st, m.dim, layer, nullptr, slot_id_, model_.d_slot_mods(),
                                                  NemochonkModel::kMaxSteerSlots, model_.d_steer_bases(),
                                                  NemochonkModel::kMaxSteerSets, stream_);
                        kernels::wide_residual_write(s_ptr, d_ffn_out_, nullptr, bw.ffn_conn.write_logit,
                                                     bw.ffn_conn.retention_logit, m.wide_max_forget, st, m.dim,
                                                     m.num_residuals, stream_);
                    } else {
                        kernels::wide_residual_write(s_ptr, d_ffn_out_, d_shared_out_, bw.ffn_conn.write_logit,
                                                     bw.ffn_conn.retention_logit, m.wide_max_forget, st, m.dim,
                                                     m.num_residuals, stream_);
                    }
                }
            }
        }
        if (model_.dflash2_enabled()) capture_dflash2_tap(bw, T, tap_lane, cu);
    }

    if (need_logits) {
        kernels::wide_residual_read_rmsnorm(d_streams_, model_.final_read_logit(), model_.final_norm(), d_normed_, T,
                                            m.dim, m.num_residuals, m.norm_eps, stream_, m.residual_in_fp32);
        if (model_.mtp_enabled() && d_last_hidden_ && T <= kMaxSpecWindow) {
            cudaMemcpyAsync(d_last_hidden_, d_normed_, static_cast<size_t>(T) * m.dim * sizeof(float),
                            cudaMemcpyDeviceToDevice, cu);
            last_win_pos_ = pos;
        }
        dense_linear(d_normed_, model_.output_weight(), d_logits_, T);
    }

    last_T_ = T;
    return {};
}

void NemochonkSession::record_decode_doorbell_body(int T, bool save_gdp_snaps, bool graph_dpos, int64_t eager_pos,
                                                   int max_keys) {
    const auto& m = model_.meta();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    const moengine::kernels::PdlScope pdl(true, true);
    kernels::wide_residual_init_gather(model_.tok_embeddings_device(), d_emb_tok_, d_streams_, T, m.dim,
                                       m.vocab_size, m.num_residuals, stream_);

    const int q_dim = m.gdp_n_qk_heads * m.gdp_qk_head_dim;
    const int k_dim = m.gdp_n_qk_heads * m.gdp_num_householder * m.gdp_qk_head_dim;
    const int v_dim = m.gdp_n_v_heads * m.gdp_num_householder * m.gdp_v_head_dim;
    const int gdp_ch = q_dim + k_dim + v_dim;
    const int max_groups = T * m.num_experts_per_tok;
    const void* const* d_tbl = model_.expert_cache().d_expert_table_void();

    for (const auto& bw : model_.blocks()) {
        const bool is_moe = (bw.spec.ffn == load::FfnKind::Moe && m.shortcut_moe);
        // The routed-expert routing + grouped MXFP8xMXFP4 run on side_stream_ beside the mixer and the shared expert. The
        // gate/down_proj projections must stay off d_wgemm_act_ (the mixer quantizes into it concurrently), which
        // holds because both are BF16; any other layout keeps the serial path.
        const bool fork_moe = is_moe && bw.moe.gate.bf16 && bw.moe.down_proj.bf16 && fork_moe_ok_;
        cudaEvent_t moe_join_ev = nullptr;
        if (is_moe) {
            // Read the shortcut residual stream before the mixer writes it back.
            kernels::wide_residual_read_rmsnorm(d_streams_, bw.moe.shortcut_read_logit, bw.moe.shortcut_norm,
                                                d_shortcut_normed_, T, m.dim, m.num_residuals, m.norm_eps, stream_,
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
            dense_linear2(d_shortcut_normed_, bw.moe.gate, d_router_logits_, m.num_experts, bw.moe.down_proj, d_latent_in_,
                       m.expert_latent_dim, T);
            const auto* xf_moe = model_.xform();
            if (xf_moe != nullptr && (xf_moe->has_moe_route_score_bias() || xf_moe->has_moe_route_post_topk())) [[unlikely]] {
                MoERouteViewDev rv{};
                rv.router_logits = d_router_logits_;
                rv.router_bias = bw.moe.router_biases;
                rv.d_expert_table = reinterpret_cast<const void* const*>(d_tbl);
                rv.moe_idx = bw.spec.moe_idx;
                rv.topk_ids = d_router_ids_;
                rv.topk_weights = d_router_w_;
                rv.n_tokens = T;
                rv.n_experts = m.num_experts;
                rv.top_k = m.num_experts_per_tok;
                rv.routed_scale = m.routed_scale;
                rv.layer = bw.spec.block_idx;
                const auto slot = on_side_stream_ ? plugins::StreamSlot::Side : plugins::StreamSlot::Main;
                if (xf_moe->has_moe_route_score_bias()) {
                    (void) xf_moe->moe_route_score_bias(rv, slot, static_cast<cudaStream_t>(stream_));
                }
                kernels::sigmoid_bias_topk_router(d_router_logits_, bw.moe.router_biases, d_router_ids_, d_router_w_, T,
                                                  m.num_experts, m.num_experts_per_tok, m.routed_scale, stream_);
                if (xf_moe->has_moe_route_post_topk()) {
                    (void) xf_moe->moe_route_post_topk(rv, slot, static_cast<cudaStream_t>(stream_));
                }
            } else {
                kernels::sigmoid_bias_topk_router(d_router_logits_, bw.moe.router_biases, d_router_ids_, d_router_w_, T,
                                                  m.num_experts, m.num_experts_per_tok, m.routed_scale, stream_);
            }
            kernels::doorbell_plan_and_ring(d_router_ids_, d_router_w_, d_latent_in_, d_tbl, bw.spec.moe_idx,
                                            m.num_experts, T, m.num_experts_per_tok, m.expert_latent_dim, d_win_id_,
                                            d_grp_blobs_, d_grp_offsets_, d_grp_tokens_, d_grp_slots_,
                                            d_grp_weights_, d_hit_ng_, d_doorbell_, stream_);
            auto* x_act = static_cast<moengine::kernels::Mxfp4ActBlock32*>(d_x_mx8_);
            auto* h_fp32 = static_cast<float*>(d_h_mx8_);
            moengine::kernels::mxfp4_act_quantize(d_latent_in_, x_act, T, m.expert_latent_dim, stream_);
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

        // Mixer (runs in parallel with host CPU pool computing any RAM misses!).
        kernels::wide_residual_read_rmsnorm(d_streams_, bw.attn_conn.read_logit, bw.attn_norm, d_normed_, T, m.dim,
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
                              bw.gdp.wo_gate.rows, T);
            } else {
                dense_linear3(d_normed_, bw.gdp.wq, d_gdp_qkv_in_, gdp_ch, bw.gdp.wk, d_gdp_qkv_in_ + q_dim, gdp_ch,
                              bw.gdp.wv, d_gdp_qkv_in_ + q_dim + k_dim, gdp_ch, T);
                dense_linear_packed(d_normed_, bw.gdp.wo_gate, d_gdp_gate_, T);
            }
            bf16_tiny_linear(d_normed_, bw.gdp.w_decay, d_gdp_decay_, T, m.dim, m.gdp_n_v_heads, stream_);
            bf16_tiny_linear(d_normed_, bw.gdp.w_beta, d_gdp_beta_, T, m.dim, m.gdp_n_v_heads * m.gdp_num_householder,
                             stream_);

            const int gdp_idx = bw.spec.gdp_idx;
            float* conv_st = gdp_conv_state_ + static_cast<size_t>(gdp_idx) * gdp_ch * (m.gdp_conv_kernel - 1);
            const size_t ssm_layer_elems =
                static_cast<size_t>(m.gdp_n_v_heads) * m.gdp_v_head_dim * m.gdp_qk_head_dim;
            float* ssm_st = gdp_ssm_state_ + static_cast<size_t>(gdp_idx) * ssm_layer_elems;
            const bool replay_window = save_gdp_snaps && T >= 1 && T <= kMaxSpecWindow && gdp_rec_in_ &&
                                       gdp_rec_decay_ && gdp_rec_beta_ && gdp_ssm_win_;
            const float* gdp_prep = nullptr;
            float* ssm_out = nullptr;
            if (replay_window) {
                float* rec_in = gdp_rec_in_ + static_cast<size_t>(gdp_idx) * kMaxSpecWindow * gdp_ch;
                float* rec_dec = gdp_rec_decay_ + static_cast<size_t>(gdp_idx) * kMaxSpecWindow * m.gdp_n_v_heads;
                float* rec_beta = gdp_rec_beta_ + static_cast<size_t>(gdp_idx) * kMaxSpecWindow * m.gdp_n_v_heads *
                                                         m.gdp_num_householder;
                cudaMemcpyAsync(rec_dec, d_gdp_decay_, static_cast<size_t>(T) * m.gdp_n_v_heads * sizeof(float),
                                cudaMemcpyDeviceToDevice, cu);
                cudaMemcpyAsync(rec_beta, d_gdp_beta_,
                                static_cast<size_t>(T) * m.gdp_n_v_heads * m.gdp_num_householder * sizeof(float),
                                cudaMemcpyDeviceToDevice, cu);
                kernels::gdp_conv1d_silu_record(conv_st, d_gdp_qkv_in_, bw.gdp.conv_w, d_gdp_qkv_out_, rec_in, T,
                                                gdp_ch, m.gdp_conv_kernel, stream_, model_.bf16_conv_state());
                if (m.gdp_qk_head_dim == 128 && m.gdp_num_householder <= 4 && d_gdp_prep_) {
                    kernels::gdp_prep(d_gdp_qkv_out_, d_gdp_decay_, d_gdp_beta_, bw.gdp.a_log, bw.gdp.dt_bias,
                                      d_gdp_prep_, T, m.gdp_n_v_heads, m.gdp_qk_head_dim, m.gdp_v_head_dim,
                                      m.gdp_num_householder, stream_);
                    gdp_prep = d_gdp_prep_;
                }
                ssm_out = gdp_ssm_win_ + static_cast<size_t>(gdp_idx) * ssm_layer_elems;
            } else {
                kernels::gdp_conv1d_silu(conv_st, d_gdp_qkv_in_, bw.gdp.conv_w, d_gdp_qkv_out_, T, gdp_ch,
                                         m.gdp_conv_kernel, stream_, nullptr, 0, model_.bf16_conv_state());
            }
            kernels::gdp_recurrence(ssm_st, d_gdp_qkv_out_, d_gdp_decay_, d_gdp_beta_, bw.gdp.a_log, bw.gdp.dt_bias,
                                    d_gdp_y_, T, m.gdp_n_v_heads, m.gdp_qk_head_dim, m.gdp_v_head_dim,
                                    m.gdp_num_householder, stream_, nullptr, 0, gdp_prep, ssm_out);
            kernels::gdp_gated_rmsnorm(d_gdp_y_, d_gdp_gate_, bw.gdp.o_norm, d_gdp_ynorm_, T, m.gdp_n_v_heads,
                                       m.gdp_v_head_dim, m.norm_eps, stream_);
            dense_linear(d_gdp_ynorm_, bw.gdp.wo, d_mixer_out_, T);
        } else {
            dense_linear3(d_normed_, bw.dsa.wq, d_dsa_q_, m.n_heads * m.head_dim, bw.dsa.wk, d_dsa_k_, m.head_dim,
                       bw.dsa.wv, d_dsa_v_, m.head_dim, T);
            uint8_t* idx_k_cache = dsa_idx_k_arrays_[static_cast<size_t>(bw.spec.dsa_idx)].data();
            const auto main_idx_fmt = model_.main_idx_bf16() ? kernels::IdxFmt::Bf16 : kernels::IdxFmt::Fp8;
            if (bw.spec.has_indexer) {
                dense_linear_packed(d_normed_, bw.dsa.idx_wk, d_idx_k_, T);
                indexer_layernorm(d_idx_k_, bw.dsa.idx_k_norm_w, bw.dsa.idx_k_norm_b, T,
                                  m.dsa_head_dim, m.dsa_norm_eps, d_idx_k_norm_, stream_);
                if (graph_dpos) {
                    if (max_keys <= m.dsa_topk) {
                        kernels::dsa_indexer_append_causal_dpos(d_idx_k_norm_, idx_k_cache, d_topk_idx_, d_topk_cnt_,
                                                                T, d_pos_, m.dsa_head_dim, m.dsa_topk, stream_,
                                                                main_idx_fmt, m.dsa_idx_k_amax_floor);
                    } else {
                        indexer_layernorm(d_normed_, bw.dsa.idx_q_norm_w, bw.dsa.idx_q_norm_b, T,
                                          m.dim, m.dsa_norm_eps, d_idx_q_in_, stream_);
                        dense_linear(d_idx_q_in_, bw.dsa.idx_wq, d_idx_q_, T);
                        bf16_tiny_linear(d_normed_, bw.dsa.idx_w_proj, d_idx_w_, T, m.dim, m.dsa_n_heads, stream_);
                        kernels::dsa_indexer_append_and_topk_dpos(
                            d_idx_q_, d_idx_k_norm_, d_idx_w_, idx_k_cache, d_idx_scores_, d_dsa_sel_, d_topk_idx_,
                            d_topk_cnt_, T, d_pos_, max_keys, static_cast<int>(max_ctx_), m.dsa_n_heads,
                            m.dsa_head_dim, m.dsa_topk, stream_, main_idx_fmt, m.dsa_idx_q_amax_floor,
                            m.dsa_idx_k_amax_floor);
                    }
                } else {
                    indexer_layernorm(d_normed_, bw.dsa.idx_q_norm_w, bw.dsa.idx_q_norm_b, T,
                                      m.dim, m.dsa_norm_eps, d_idx_q_in_, stream_);
                    dense_linear(d_idx_q_in_, bw.dsa.idx_wq, d_idx_q_, T);
                    bf16_tiny_linear(d_normed_, bw.dsa.idx_w_proj, d_idx_w_, T, m.dim, m.dsa_n_heads, stream_);
                    kernels::dsa_indexer_append_and_topk(d_idx_q_, d_idx_k_norm_, d_idx_w_, idx_k_cache, d_idx_scores_,
                                                         d_dsa_sel_,
                                                         d_topk_idx_, d_topk_cnt_, T, static_cast<int>(eager_pos),
                                                         static_cast<int>(max_ctx_), m.dsa_n_heads, m.dsa_head_dim,
                                                         m.dsa_topk, stream_, main_idx_fmt, m.dsa_idx_q_amax_floor,
                                                         m.dsa_idx_k_amax_floor);
                }
            }
            uint8_t* kv_cache = dsa_kv_data(bw.spec.dsa_idx);
            const auto main_kv_fmt = model_.main_kv_bf16() ? kernels::KvFmt::Bf16 : kernels::KvFmt::Fp8;
            NemochonkSession* stage_owner = shared_owner_ ? shared_owner_ : this;
            const kernels::DsaHostKvStage* host_stage =
                (kv_on_host_ && stage_owner->host_kv_stage_.kv != nullptr) ? &stage_owner->host_kv_stage_ : nullptr;
            if (graph_dpos) {
                kernels::dsa_sparse_mqa_dpos(d_dsa_q_, d_dsa_k_, d_dsa_v_, kv_cache, main_kv_fmt,
                                             d_topk_idx_, d_topk_cnt_, d_dsa_out_, d_dsa_mqa_scratch_, T, d_pos_,
                                             m.n_heads, m.head_dim, m.dsa_topk, stream_, m.dsa_fp8_kv_scale_floor,
                                             host_stage);
            } else {
                kernels::dsa_sparse_mqa(d_dsa_q_, d_dsa_k_, d_dsa_v_, kv_cache, main_kv_fmt, d_topk_idx_,
                                        d_topk_cnt_, d_dsa_out_, d_dsa_mqa_scratch_, T,
                                        static_cast<int>(eager_pos), static_cast<int>(max_ctx_), m.n_heads,
                                        m.head_dim, m.dsa_topk, stream_, m.dsa_fp8_kv_scale_floor, host_stage);
            }
            dense_linear(d_dsa_out_, bw.dsa.wo, d_mixer_out_, T);
        }
        const bool steer_on = model_.any_steering_uploaded();
        if (steer_on) {
            kernels::steer_apply_rows(d_mixer_out_, T, m.dim, bw.spec.block_idx, nullptr, slot_id_,
                                      model_.d_slot_mods(), NemochonkModel::kMaxSteerSlots, model_.d_steer_bases(),
                                      NemochonkModel::kMaxSteerSets, stream_);
        }
        kernels::wide_residual_write(d_streams_, d_mixer_out_, nullptr, bw.attn_conn.write_logit,
                                     bw.attn_conn.retention_logit, m.wide_max_forget, T, m.dim, m.num_residuals,
                                     stream_);

        if (bw.spec.ffn != load::FfnKind::None) {
            kernels::wide_residual_read_rmsnorm(d_streams_, bw.ffn_conn.read_logit, bw.ffn_norm, d_normed_, T, m.dim,
                                                m.num_residuals, m.norm_eps, stream_, m.residual_in_fp32);
            if (bw.spec.ffn == load::FfnKind::Dense) {
                dense_linear(d_normed_, bw.dense.w1, d_dense_h_, T);
                kernels::clamped_relu2_inplace(d_dense_h_, static_cast<int64_t>(T) * m.hidden_dim,
                                               m.squared_relu_clamp, stream_);
                dense_linear(d_dense_h_, bw.dense.w2, d_ffn_out_, T);
                if (steer_on) {
                    kernels::steer_apply_rows(d_ffn_out_, T, m.dim, bw.spec.block_idx, nullptr, slot_id_,
                                              model_.d_slot_mods(), NemochonkModel::kMaxSteerSlots,
                                              model_.d_steer_bases(), NemochonkModel::kMaxSteerSets, stream_);
                }
                kernels::wide_residual_write(d_streams_, d_ffn_out_, nullptr, bw.ffn_conn.write_logit,
                                             bw.ffn_conn.retention_logit, m.wide_max_forget, T, m.dim, m.num_residuals,
                                             stream_);
            } else {
                const int shared_h = m.expert_hidden_dim * m.num_shared_experts;
                dense_linear(d_normed_, bw.moe.shared_w1, d_dense_h_, T);
                kernels::clamped_relu2_inplace(d_dense_h_, static_cast<int64_t>(T) * shared_h,
                                               m.squared_relu_clamp, stream_);
                dense_linear(d_dense_h_, bw.moe.shared_w2, d_shared_out_, T);

                // Join the side stream's routed experts before their latent is consumed.
                if (moe_join_ev != nullptr) cudaStreamWaitEvent(cu, moe_join_ev, 0);
                kernels::doorbell_wait_combine_slots_norm(
                    d_doorbell_, bw.spec.moe_idx, d_prefill_slots_, d_router_w_,
                    bw.moe.routed_norm, T, m.expert_latent_dim, m.num_experts_per_tok, d_win_id_, m.norm_eps,
                    d_latent_norm_, stream_);
                dense_linear(d_latent_norm_, bw.moe.up_proj, d_ffn_out_, T);
                if (steer_on) {
                    moengine::kernels::add_scaled(d_ffn_out_, d_shared_out_, nullptr,
                                                  static_cast<int64_t>(T) * m.dim, stream_);
                    kernels::steer_apply_rows(d_ffn_out_, T, m.dim, bw.spec.block_idx, nullptr, slot_id_,
                                              model_.d_slot_mods(), NemochonkModel::kMaxSteerSlots,
                                              model_.d_steer_bases(), NemochonkModel::kMaxSteerSets, stream_);
                    kernels::wide_residual_write(d_streams_, d_ffn_out_, nullptr, bw.ffn_conn.write_logit,
                                                 bw.ffn_conn.retention_logit, m.wide_max_forget, T, m.dim,
                                                 m.num_residuals, stream_);
                } else {
                    kernels::wide_residual_write(d_streams_, d_ffn_out_, d_shared_out_, bw.ffn_conn.write_logit,
                                                 bw.ffn_conn.retention_logit, m.wide_max_forget, T, m.dim,
                                                 m.num_residuals, stream_);
                }
            }
        }
        if (model_.dflash2_enabled()) capture_dflash2_tap(bw, T, 0, cu);
    }

    kernels::wide_residual_read_rmsnorm(d_streams_, model_.final_read_logit(), model_.final_norm(), d_normed_, T, m.dim,
                                        m.num_residuals, m.norm_eps, stream_, m.residual_in_fp32);
    if (model_.mtp_enabled() && d_last_hidden_ && T <= kMaxSpecWindow) {
        cudaMemcpyAsync(d_last_hidden_, d_normed_, static_cast<size_t>(T) * m.dim * sizeof(float),
                        cudaMemcpyDeviceToDevice, cu);
    }
}

void NemochonkSession::record_doorbell_hits(int moe_idx, const kernels::NemochonkDoorbellLayer* lay) {
    const auto& m = model_.meta();
    auto& cache = model_.expert_cache();
    auto& promo = model_.expert_promo();
    uint32_t hit_ng = std::min<uint32_t>(lay->hit_ng, static_cast<uint32_t>(kernels::kDoorbellMaxPairs));
    const size_t base = static_cast<size_t>(moe_idx) * static_cast<size_t>(m.num_experts);
    for (uint32_t g = 0; g < hit_ng; ++g) {
        int eid = lay->hit_eids[g];
        cache.touch_hit(moe_idx, eid, 1, /*count_hits=*/false);
        if (eid >= 0 && eid < m.num_experts && base + static_cast<size_t>(eid) < promo.miss_freq.size()) {
            promo.miss_freq[base + static_cast<size_t>(eid)] = 0;
        }
    }
}

void NemochonkSession::record_doorbell_miss(int moe_idx, int eid) {
    const auto& m = model_.meta();
    auto& cache = model_.expert_cache();
    auto& promo = model_.expert_promo();
    if (eid < 0 || eid >= m.num_experts) return;
    size_t idx = static_cast<size_t>(moe_idx) * static_cast<size_t>(m.num_experts) + static_cast<size_t>(eid);
    if (idx >= promo.miss_freq.size()) return;
    if (promo.miss_freq[idx] < 255) ++promo.miss_freq[idx];
    // Admit immediately while warming up an underfilled cache; once full, require >=2 misses to filter 1-off tail experts.
    if (!cache.is_full() || promo.miss_freq[idx] >= 2) {
        promo.pending_promos.emplace_back(moe_idx, eid);
    }
}

void NemochonkSession::flush_pending_promos(int protect_from_layer) {
    auto& cache = model_.expert_cache();
    auto& promo = model_.expert_promo();
    ++promo.promo_epoch;
    if (!promo.pending_promos.empty()) {
        const auto& m = model_.meta();
        const int total_layers = std::max(1, m.total_moe_layers());
        std::sort(promo.pending_promos.begin(), promo.pending_promos.end());
        promo.pending_promos.erase(std::unique(promo.pending_promos.begin(), promo.pending_promos.end()),
                                   promo.pending_promos.end());

        const uint32_t rot = promo.promo_epoch % static_cast<uint32_t>(total_layers);
        auto score_gt = [&](const std::pair<int, int>& a, const std::pair<int, int>& b) {
            size_t ia = static_cast<size_t>(a.first) * static_cast<size_t>(m.num_experts) + static_cast<size_t>(a.second);
            size_t ib = static_cast<size_t>(b.first) * static_cast<size_t>(m.num_experts) + static_cast<size_t>(b.second);
            uint8_t fa = ia < promo.miss_freq.size() ? promo.miss_freq[ia] : 0;
            uint8_t fb = ib < promo.miss_freq.size() ? promo.miss_freq[ib] : 0;
            if (fa != fb) return fa > fb;
            // Rotating layer tie-breaker prevents early layers from starving later layers.
            uint32_t la = (static_cast<uint32_t>(a.first) + rot) % static_cast<uint32_t>(total_layers);
            uint32_t lb = (static_cast<uint32_t>(b.first) + rot) % static_cast<uint32_t>(total_layers);
            if (la != lb) return la < lb;
            return a.second < b.second;
        };
        // A steady-state window promotes at most 8 experts so the async PCIe copies stay hidden behind sampling,
        // GDP replay and MTP drafting of the same window; while warming up an underfilled cache, admit up to 24
        // (~1.5 ms H2D, overlapping cleanly with verify head + MTP drafting without stalling the next window).
        const size_t limit = cache.is_full() ? 8 : 24;
        if (promo.pending_promos.size() > limit) {
            std::partial_sort(promo.pending_promos.begin(),
                              promo.pending_promos.begin() + static_cast<ptrdiff_t>(limit),
                              promo.pending_promos.end(), score_gt);
            promo.pending_promos.resize(limit);
        } else {
            std::sort(promo.pending_promos.begin(), promo.pending_promos.end(), score_gt);
        }

        const uint64_t layer_bytes = model_.host_expert_layer_bytes();
        bool any = false;
        std::vector<std::pair<int, int>> deferred;
        for (const auto& [moe_idx, eid] : promo.pending_promos) {
            if (cache.fetch(moe_idx, eid, model_.host_expert_arena(), layer_bytes, copy_stream_, false,
                            protect_from_layer) == nullptr) {
                deferred.emplace_back(moe_idx, eid);   // every slot pinned by an in-flight layer: retry next window
                continue;
            }
            size_t idx = static_cast<size_t>(moe_idx) * static_cast<size_t>(m.num_experts) + static_cast<size_t>(eid);
            if (idx < promo.miss_freq.size()) promo.miss_freq[idx] = 0;
            any = true;
        }
        if (any) {
            cudaEventRecord(static_cast<cudaEvent_t>(copy_event_), static_cast<cudaStream_t>(copy_stream_));
            promo.promo_pending = true;
        }
        promo.pending_promos.swap(deferred);
    }
    if ((promo.promo_epoch & 63u) == 0) {
        for (auto& f : promo.miss_freq) f >>= 1;
    }
}

model::Result NemochonkSession::run_decode_doorbell(const int32_t* tokens, int T, int64_t pos, bool save_gdp_snaps) {
    if (pos < 0 || pos + T > max_ctx_) {
        return {model::Status::Refused, "nemochonk: position exceeds max_context"};
    }
    if (pos == 0) reset_state();

    const auto& m = model_.meta();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    cudaEvent_t copy_ev = static_cast<cudaEvent_t>(copy_event_);

    // Wait for any async hot-expert promotions from the previous window (on any sibling session) before updating the
    // shared device table.
    auto& cache = model_.expert_cache();
    auto& promo = model_.expert_promo();
    if (promo.promo_pending) {
        cudaStreamWaitEvent(cu, copy_ev, 0);
        promo.promo_pending = false;
    }
    // Ensure host-KV VRAM staging BEFORE syncing d_expert_table_ so any expert-cache slots shed by
    // lend_vram_for_kv() are reflected in the device table before the decode graph reads it.
    if (kv_on_host_) (void) ensure_host_kv_staging();
    cache.sync_device_table(stream_);

    const uint32_t win_seq = model_.next_doorbell_win_seq();
    *h_win_id_ = win_seq;
    *h_pos_ = static_cast<int32_t>(pos);
    cudaMemcpyAsync(d_win_id_, h_win_id_, sizeof(uint32_t), cudaMemcpyHostToDevice, cu);
    cudaMemcpyAsync(d_pos_, h_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, cu);

    std::memcpy(h_emb_tok_, tokens, static_cast<size_t>(T) * sizeof(int32_t));
    cudaMemcpyAsync(d_emb_tok_, h_emb_tok_, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, cu);

    const int snap_idx = save_gdp_snaps ? 1 : 0;
    const int bucket = decode_ctx_bucket(pos + T, m.dsa_topk);
    const int max_keys = decode_ctx_bucket_max_keys(bucket, m.dsa_topk, max_ctx_);
    const bool can_graph = !graph_capture_failed_[T][snap_idx][bucket];
    if (can_graph) {
        if (!decode_graphs_[T][snap_idx][bucket]) {
            cudaGraph_t graph = nullptr;
            cudaError_t ce = cudaStreamBeginCapture(cu, cudaStreamCaptureModeThreadLocal);
            if (ce == cudaSuccess) {
                record_decode_doorbell_body(T, save_gdp_snaps, true, 0, max_keys);
                ce = cudaStreamEndCapture(cu, &graph);
                if (ce == cudaSuccess && graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    ce = cudaGraphInstantiate(&exec, graph, 0);
                    if (ce == cudaSuccess) {
                        decode_graphs_[T][snap_idx][bucket] = exec;
                    }
                    cudaGraphDestroy(graph);
                }
            }
            if (!decode_graphs_[T][snap_idx][bucket]) {
                (void) cudaGetLastError();
                moengine::log::warn("moengine nemochonk",
                                    "decode CUDA graph capture failed (T=%d, snap=%d, bucket=%d): %s; "
                                    "falling back to eager decode",
                                    T, snap_idx, bucket, cudaGetErrorString(ce));
                graph_capture_failed_[T][snap_idx][bucket] = true;
            }
        }
        if (decode_graphs_[T][snap_idx][bucket]) {
            const cudaError_t le =
                cudaGraphLaunch(static_cast<cudaGraphExec_t>(decode_graphs_[T][snap_idx][bucket]), cu);
            if (le != cudaSuccess) {
                return {model::Status::Error,
                        std::string("nemochonk: decode CUDA graph launch failed: ") + cudaGetErrorString(le)};
            }
            if (save_gdp_snaps && T >= 1 && T <= kMaxSpecWindow && gdp_rec_in_ && gdp_rec_decay_ && gdp_rec_beta_ &&
                gdp_ssm_win_ && shared_owner_ != nullptr) {
                shared_owner_->gdp_ssm_win_owner_ = this;
            }
        } else {
            return run_tokens(tokens, T, pos, true, save_gdp_snaps, nullptr, 0);
        }
    } else {
        return run_tokens(tokens, T, pos, true, save_gdp_snaps, nullptr, 0);
    }

    // Service all 28 MoE doorbells on the host CPU pool in parallel with the GPU!
    const uint64_t layer_bytes = model_.host_expert_layer_bytes();
    const uint64_t blob_bytes = m.expert_blob_bytes();
    const size_t w1_bytes = static_cast<size_t>(m.expert_w1_bytes());
    const int n_pairs = T * m.num_experts_per_tok;

    // When every routed expert is resident on the card (#3087) the graph's hits are all local: bypass the
    // per-layer mapped-memory hand-off and its host spin entirely.
    if (model_.expert_cache().all_resident()) {
        model_.expert_cache().hits += static_cast<uint64_t>(n_pairs) * static_cast<uint64_t>(m.n_moe);
    } else {
    for (int l = 0; l < m.n_moe; ++l) {
        auto* lay = &h_doorbell_->layers[l];
        uint32_t seq_val = 0;
        std::string derr;
        if (!doorbell_host_wait_seq(h_doorbell_, lay, win_seq, cu, "decode", l, seq_val, derr)) {
            return {model::Status::Error, derr};
        }
        int miss_ng = static_cast<int>(seq_val & 0xffu);
        if (miss_ng > 0) {
            CpuExpertGroup groups[kernels::kDoorbellMaxPairs];
            int miss_pairs = lay->miss_offsets[miss_ng];
            for (int g = 0; g < miss_ng; ++g) {
                groups[g] = {lay->miss_eids[g], lay->miss_offsets[g], lay->miss_offsets[g + 1]};
            }
            const uint8_t* layer_base = model_.host_expert_arena() + static_cast<uint64_t>(l) * layer_bytes;
            cpu_pool_->start(layer_base, blob_bytes, w1_bytes, m.squared_relu_clamp, lay->latent_in, T, groups,
                             miss_ng, lay->miss_tokens, lay->miss_weights, lay->miss_slots,
                             m.num_experts_per_tok, lay->latent_cpu_slots, false);
            cpu_pool_->wait_only();
            doorbell_host_done_store(lay, win_seq);

            // Bookkeeping runs strictly OFF the GPU critical path (after doorbell_host_done_store unblocks GPU).
            record_doorbell_hits(l, lay);
            for (int g = 0; g < miss_ng; ++g) {
                record_doorbell_miss(l, groups[g].expert_id);
            }
            model_.expert_cache().misses += static_cast<uint64_t>(miss_pairs);
            model_.expert_cache().hits += static_cast<uint64_t>(n_pairs - miss_pairs);
        } else {
            record_doorbell_hits(l, lay);
            model_.expert_cache().hits += static_cast<uint64_t>(n_pairs);
        }
    }
    }

    // Kick off the missed experts' async H2D promotions now, while the GPU finishes this window and the host samples
    // and drafts: the copies on copy_stream_ overlap sample_tokens, decode_kept and the MTP chain. The window's last
    // main MoE layer and the MTP layer may still be read on the card, so their slots are pinned against eviction.
    flush_pending_promos(std::max(0, m.n_moe - 1));

    if (model_.mtp_enabled() && d_last_hidden_ && T <= kMaxSpecWindow) {
        last_win_pos_ = pos;
    }
    last_T_ = T;
    return {};
}


bool NemochonkSession::ensure_prefill_staging(std::string& err) {
    if (d_prefill_act_ != nullptr) return true;
    const auto& m = model_.meta();
    const int shared_h = m.expert_hidden_dim * m.num_shared_experts;
    int max_cols = std::max({2 * m.dim, m.hidden_dim, shared_h, m.n_heads * m.head_dim,
                             m.gdp_n_v_heads * m.gdp_v_head_dim, m.expert_latent_dim, m.dim,
                             m.dsa_n_heads * m.dsa_head_dim});
    if (max_cols % 128 != 0) max_cols = (max_cols + 127) / 128 * 128;
    const size_t need = p8::act_bytes(kSubChunk, max_cols);
    // Ask the expert cache's tail for room above the reserve first; on any failure give those slots straight back.
    if (!model_.lend_vram_for_kv(need)) {
        model_.reclaim_vram_from_kv();
        err = "no VRAM for MXFP8 prefill planes (" + std::to_string(need) + " B)";
        return false;
    }
    if (cudaMalloc(&d_prefill_act_, need) != cudaSuccess) {
        const cudaError_t ce = cudaGetLastError();
        d_prefill_act_ = nullptr;
        model_.reclaim_vram_from_kv();
        err = std::string("cudaMalloc failed for MXFP8 prefill planes (") + std::to_string(need) +
              " B): " + cudaGetErrorString(ce);
        return false;
    }
    d_prefill_act_bytes_ = need;
    return true;
}

model::Result NemochonkSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {};
    if (!ensure_kv_capacity(r.pos + r.n_tokens)) {
        return {model::Status::Error, "nemochonk: elastic KV grow failed"};
    }
    if (mtp_pending_T_ > 0 && last_window_pos_ >= 0) {
        settle_mtp_pending(static_cast<int>(r.pos - last_window_pos_));
    }
    if (dflash2_pending_T_ > 0 && last_window_pos_ >= 0) {
        settle_dflash2_pending(static_cast<int>(r.pos - last_window_pos_));
    }
    bool windows = false;
    if (r.n_tokens >= 16) {
        std::string serr;
        if (!ensure_prefill_staging(serr)) {
            moengine::log::warn("moengine nemochonk", "prefill staging: %s; reading in decode windows", serr.c_str());
            model_.reclaim_vram_from_kv();
            windows = true;
        }
    }
    const auto release_staging = [&]() { release_prefill_staging(); };
    int done = 0;
    while (done < r.n_tokens) {
        const int max_chunk =
            windows ? kMaxSpecWindow : (mx8_grp_ok_ ? prefill_cap_ : std::min(prefill_cap_, kGroupedMx8MaxChunk));
        const int chunk = std::min(max_chunk, r.n_tokens - done);
        const int64_t chunk_pos = r.pos + done;
        model::Result res = run_tokens(r.tokens + done, chunk, chunk_pos, false, false, nullptr, 1);
        if (!res.ok()) {
            release_staging();
            return res;
        }
        if (model_.dflash2_enabled()) {
            const int nt = std::min(chunk, Dflash2Drafter::kTapRows);
            cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
            std::string derr;
            if (!model_.dflash2().commit(1, sess_idx_, 0, nt, chunk_pos + chunk - nt,
                                         static_cast<cudaStream_t>(stream_), derr)) {
                release_staging();
                return {model::Status::Error, "nemochonk: " + derr};
            }
        }
        if (model_.mtp_enabled() && d_pre_norm_h_) {
            const auto& m = model_.meta();
            kernels::wide_residual_read_rmsnorm(d_streams_, model_.final_read_logit(), model_.final_norm(),
                                                d_pre_norm_h_, chunk, m.dim, m.num_residuals, m.norm_eps, stream_,
                                                m.residual_in_fp32);
            mtp_populate_rows(d_pre_norm_h_, mtp_h_carry_valid_ ? d_mtp_h_carry_ : nullptr, r.tokens + done, chunk_pos,
                              chunk);
            cudaMemcpyAsync(d_mtp_h_carry_, d_pre_norm_h_ + static_cast<size_t>(chunk - 1) * m.dim,
                            static_cast<size_t>(m.dim) * sizeof(float), cudaMemcpyDeviceToDevice,
                            static_cast<cudaStream_t>(stream_));
            mtp_h_carry_valid_ = true;
            const int64_t next_slot = chunk_pos + chunk - 1;
            if (next_slot > mtp_dirty_from_) mtp_dirty_from_ = next_slot;
        }
        done += chunk;
        cur_pos_ = chunk_pos + chunk;
        if (r.progress) r.progress(done);
        if (r.stop && r.stop()) break;
    }
    last_win_pos_ = -1;  // a prompt read leaves no target hidden for drafting from
    const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
    if (se != cudaSuccess) {
        release_staging();
        return {model::Status::Error, std::string("nemochonk: prefill sync failed: ") + cudaGetErrorString(se)};
    }
    // Keep d_prefill_act_ (~7.6 MiB) persistent across consecutive prefill chunks and multi-turn prompts to eliminate
    // per-chunk cudaMalloc/cudaFree and VMM lend/reclaim churn (released on reset(), kv_room_take(), SLEEP, or dtor).
    packed_fmt_ = PackFmt::None;
    packed_cols_ = 0;
    packed_T_ = 0;
    return {};
}

model::Result NemochonkSession::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                             model::ImageGrid& grid) {
    const auto& m = model_.meta();
    ImageEncoder& enc = model_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "nemochonk: started without --vision"};
    if (!m.vision.present) return {model::Status::Error, "nemochonk: this checkpoint has no image encoder"};
    const int E = m.dim;
    auto token_embedding = [&](int id, std::vector<float>& out) -> bool {
        if (id < 0 || id >= m.vocab_size) return false;
        const uint16_t* h = model_.tok_embeddings_host();
        if (h == nullptr) return false;
        out.resize(static_cast<size_t>(E));
        const uint16_t* row = h + static_cast<size_t>(id) * E;
        for (int i = 0; i < E; ++i) {
            const uint32_t u = static_cast<uint32_t>(row[i]) << 16;
            std::memcpy(out.data() + i, &u, 4);
        }
        return true;
    };
    std::vector<float> brk, end;
    if (!token_embedding(m.vision.image_break_token_id, brk) || !token_embedding(m.vision.image_end_token_id, end))
        return {model::Status::Error, "nemochonk: reading the image tokens' embeddings failed"};

    if (cudaDeviceSynchronize() != cudaSuccess) {  // sync-ok: settle device before vision encoder
        (void) cudaGetLastError();
        return {model::Status::Error, "nemochonk: the device did not settle before the image encoder"};
    }
    model_.expert_promo().promo_pending = false;

    const uint64_t room = enc.region_bytes();
    std::string err;
    uint8_t* region = nullptr;
    int lent_slots = 0;
    if (model_.expert_cache().lend_region(room, region, lent_slots)) {
        struct ReturnLoan {
            core::ElasticExpertCache* cache;
            int slots;
            ~ReturnLoan() { if (cache && slots > 0) cache->return_region(slots); }
        } loan{&model_.expert_cache(), lent_slots};
        if (!enc.encode(data, bytes, brk.data(), end.data(), rows, n_rows, err, region, room))
            return {model::Status::Error, "nemochonk: image encoder: " + err};
        grid = {};
        return {};
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return {model::Status::Error, "nemochonk: cannot read the free device memory for the image encoder"};
    }
    if (free_b < room) {
        return {model::Status::Refused,
                "nemochonk: no room on the card for the image encoder (" + std::to_string(room >> 20) + " MiB)"};
    }
    if (!enc.encode(data, bytes, brk.data(), end.data(), rows, n_rows, err, nullptr, 0))
        return {model::Status::Error, "nemochonk: image encoder: " + err};
    grid = {};
    return {};
}

model::Result NemochonkSession::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) {
    if (n_rows <= 0 || rows == nullptr) return {model::Status::Error, "nemochonk: a picture of no rows"};
    if (pos < 0 || pos + n_rows > max_ctx_)
        return {model::Status::Refused, "nemochonk: the picture passes the context"};
    if (!ensure_kv_capacity(pos + n_rows))
        return {model::Status::Error, "nemochonk: elastic KV grow failed"};
    if (mtp_pending_T_ > 0 && last_window_pos_ >= 0)
        settle_mtp_pending(static_cast<int>(pos - last_window_pos_));
    if (dflash2_pending_T_ > 0 && last_window_pos_ >= 0)
        settle_dflash2_pending(static_cast<int>(pos - last_window_pos_));
    const auto& m = model_.meta();
    const int32_t img_token = m.vision.image_token_id >= 0 ? m.vision.image_token_id : 0;
    bool windows = false;
    if (n_rows >= 16) {
        std::string serr;
        if (!ensure_prefill_staging(serr)) {
            moengine::log::warn("moengine nemochonk",
                                "vision prefill staging: %s; reading in decode windows", serr.c_str());
            model_.reclaim_vram_from_kv();
            windows = true;
        }
    }
    int done = 0;
    while (done < n_rows) {
        const int max_chunk =
            windows ? kMaxSpecWindow : (mx8_grp_ok_ ? prefill_cap_ : std::min(prefill_cap_, kGroupedMx8MaxChunk));
        const int chunk = std::min(max_chunk, n_rows - done);
        const int64_t chunk_pos = pos + done;
        model::Result res = run_tokens(nullptr, chunk, chunk_pos, false, false,
                                       rows + static_cast<size_t>(done) * m.dim, 1);
        if (!res.ok()) return res;
        if (model_.dflash2_enabled()) {
            const int nt = std::min(chunk, Dflash2Drafter::kTapRows);
            cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
            std::string derr;
            if (!model_.dflash2().commit(1, sess_idx_, 0, nt, chunk_pos + chunk - nt,
                                         static_cast<cudaStream_t>(stream_), derr)) {
                return {model::Status::Error, "nemochonk: " + derr};
            }
        }
        if (model_.mtp_enabled() && d_pre_norm_h_) {
            kernels::wide_residual_read_rmsnorm(d_streams_, model_.final_read_logit(), model_.final_norm(),
                                                d_pre_norm_h_, chunk, m.dim, m.num_residuals, m.norm_eps, stream_,
                                                m.residual_in_fp32);
            std::vector<int32_t> next(static_cast<size_t>(chunk), img_token);
            mtp_populate_rows(d_pre_norm_h_, mtp_h_carry_valid_ ? d_mtp_h_carry_ : nullptr, next.data(), chunk_pos,
                              chunk);
            cudaMemcpyAsync(d_mtp_h_carry_, d_pre_norm_h_ + static_cast<size_t>(chunk - 1) * m.dim,
                            static_cast<size_t>(m.dim) * sizeof(float), cudaMemcpyDeviceToDevice,
                            static_cast<cudaStream_t>(stream_));
            mtp_h_carry_valid_ = true;
            const int64_t next_slot = chunk_pos + chunk - 1;
            if (next_slot > mtp_dirty_from_) mtp_dirty_from_ = next_slot;
        }
        done += chunk;
        cur_pos_ = chunk_pos + chunk;
    }
    last_win_pos_ = -1;
    if (cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)) != cudaSuccess)
        return {model::Status::Error, "nemochonk: the picture failed"};
    return {};
}

model::Result NemochonkSession::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0 || r.n_tokens > logit_rows_) {
        return {model::Status::Error, "nemochonk: invalid decode window size"};
    }
    if (r.pos < 0 || r.pos + r.n_tokens > max_ctx_) {
        return {model::Status::Refused, "nemochonk: position exceeds max_context"};
    }
    if (!ensure_kv_capacity(r.pos + r.n_tokens)) {
        return {model::Status::Error, "nemochonk: elastic KV grow failed"};
    }
    if (mtp_pending_T_ > 0 && last_window_pos_ >= 0) {
        settle_mtp_pending(static_cast<int>(r.pos - last_window_pos_));
    }
    if (dflash2_pending_T_ > 0 && last_window_pos_ >= 0) {
        settle_dflash2_pending(static_cast<int>(r.pos - last_window_pos_));
    }
    const bool save_snaps = (r.n_tokens > 1 || r.row_tokens != nullptr) && gdp_rec_in_ != nullptr;
    const auto& m = model_.meta();
    const int snap_idx = save_snaps ? 1 : 0;
    const int bucket = decode_ctx_bucket(r.pos + r.n_tokens, m.dsa_topk);
    if (model_.any_steering_uploaded() && !steer_graphs_armed_) {
        invalidate_kv_graphs();
        steer_graphs_armed_ = true;
    }
    logits_deferred_ = false;
    const bool use_doorbell = model_.expert_cache().d_expert_table() != nullptr &&
                              h_doorbell_ != nullptr && m.shortcut_moe && m.n_moe <= kernels::kDoorbellMaxLayers &&
                              m.expert_latent_dim <= kernels::kDoorbellMaxLatentDim && m.num_experts_per_tok <= 32 &&
                              r.n_tokens * m.num_experts_per_tok <= kernels::kDoorbellMaxPairs &&
                              !graph_capture_failed_[r.n_tokens][snap_idx][bucket];
    model::Result res = use_doorbell ? run_decode_doorbell(r.tokens, r.n_tokens, r.pos, save_snaps)
                                     : run_tokens(r.tokens, r.n_tokens, r.pos, true, save_snaps, nullptr, 0);
    if (!res.ok()) return res;
    last_window_pos_ = r.pos;
    cur_pos_ = r.pos + r.n_tokens;
    last_save_snaps_ = save_snaps;
    last_batch_replay_ = false;
    if (model_.dflash2_enabled()) {
        dflash2_pending_T_ = r.n_tokens;
        dflash2_pending_row0_ = 0;
        dflash2_pending_pos_ = r.pos;
    }

    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    if (model_.mtp_enabled() && d_last_hidden_ && (steer_mod_.flags & core::kModifierBypassMtp) == 0u) {
        std::memcpy(last_win_tokens_, r.tokens, static_cast<size_t>(r.n_tokens) * sizeof(int32_t));
        mtp_pending_T_ = r.n_tokens;
    }

    if (r.next_token || r.row_tokens) {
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
        if (model_.dflash2_enabled() && r.drawn_drafts && sampled && sp.draw_drafts && narrow && r.n_tokens > 1 &&
            d_df_draft_ids_ != nullptr) {
            sp.drafts = d_df_draft_ids_;
            sp.q_ids = d_df_q_ids_;
            sp.q_p = d_df_q_p_;
            sp.q_n = model_.dflash2().config().top_k;
            sp.n_drawn = r.n_tokens - 1;
        }
        const int* d_hist = nullptr;
        int hist_len = 0;
        if (r.history && r.history_len > 0 && sp.penalty_last_n > 0) {
            int need = r.n_tokens * r.history_len;
            if (need > history_cap_) {
                dev_free(d_history_);
                history_cap_ = 0;
                if (!dev_alloc(d_history_, static_cast<size_t>(need))) {
                    (void) cudaGetLastError();
                    return {model::Status::Error, "nemochonk: cudaMalloc failed for sampling history"};
                }
                history_cap_ = need;
            }
            const cudaError_t hme = cudaMemcpyAsync(d_history_, r.history,
                                                    static_cast<size_t>(need) * sizeof(int32_t),
                                                    cudaMemcpyHostToDevice, cu);
            if (hme != cudaSuccess) {
                (void) cudaGetLastError();
                return {model::Status::Error,
                        std::string("nemochonk: sampling history copy failed: ") + cudaGetErrorString(hme)};
            }
            d_hist = d_history_;
            hist_len = r.history_len;
        }
        const bool use_verify_screen = use_doorbell && r.logits == nullptr && !sampled && sp.logit_bias == nullptr &&
                                       d_hist == nullptr && model_.head_screen() != nullptr &&
                                       d_mx_screen_scratch_ != nullptr && r.n_tokens >= 1 && r.n_tokens <= 4;
        if (use_verify_screen) {
            if (model_.output_weight().bf16) {
                moengine::kernels::mx_screen_top1_bf16_batch(model_.head_screen(), model_.output_weight().bf16_weights(),
                                                             d_normed_, m.dim, m.vocab_size, r.n_tokens,
                                                             d_mx_screen_scratch_, d_pick_, stream_);
            } else {
                moengine::kernels::mx_screen_top1_batch(model_.head_screen(), model_.output_weight().planes,
                                                        d_normed_, m.dim, m.vocab_size, r.n_tokens,
                                                        d_mx_screen_scratch_, d_pick_, stream_);
            }
            logits_deferred_ = true;
        } else {
            if (use_doorbell) {
                dense_linear(d_normed_, model_.output_weight(), d_logits_, r.n_tokens);
            }
            moengine::kernels::sample_tokens(d_logits_, r.n_tokens, m.vocab_size, d_hist, hist_len, sp, d_pick_, stream_);
        }
        if (cudaMemcpyAsync(h_router_ids_, d_pick_, static_cast<size_t>(r.n_tokens) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
            cudaStreamSynchronize(cu) != cudaSuccess) {
            return {model::Status::Error, "nemochonk: sample readback failed"};
        }
        if (r.row_tokens) {
            std::memcpy(r.row_tokens, h_router_ids_, static_cast<size_t>(r.n_tokens) * sizeof(int32_t));
        }
        if (r.next_token) {
            *r.next_token = h_router_ids_[r.n_tokens - 1];
        }
    } else {
        if (use_doorbell) {
            dense_linear(d_normed_, model_.output_weight(), d_logits_, r.n_tokens);
        }
        if (cudaStreamSynchronize(cu) != cudaSuccess) {
            return {model::Status::Error, "nemochonk: stream synchronize failed"};
        }
    }

    if (r.logits) {
        if (cudaMemcpyAsync(r.logits, d_logits_ + static_cast<size_t>(r.n_tokens - 1) * m.vocab_size,
                            static_cast<size_t>(m.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
            cudaStreamSynchronize(cu) != cudaSuccess) {
            return {model::Status::Error, "nemochonk: logits readback failed"};
        }
    }

    // Asynchronously promote hot missed experts into ExpertVramCache between windows. The doorbell path already
    // kicked its promotions off inside run_decode_doorbell (so they overlap sampling, GDP replay and drafting).
    if (!use_doorbell) {
        flush_pending_promos();
    }
    return {};
}

model::Result NemochonkSession::copy_logits(int row, float* out) {
    if (row < 0 || row >= last_T_ || !out) {
        return {model::Status::Error, "nemochonk: invalid copy_logits row"};
    }
    const auto& m = model_.meta();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    if (logits_deferred_) {
        dense_linear(d_normed_, model_.output_weight(), d_logits_, last_T_);
        logits_deferred_ = false;
    }
    if (cudaMemcpyAsync(out, d_logits_ + static_cast<size_t>(row) * m.vocab_size,
                        static_cast<size_t>(m.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
        cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: copy_logits readback failed"};
    }
    return {};
}

model::Result NemochonkSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (n <= 0) return {};
    if (row0 < 0 || row0 + n > last_T_ || !picks || !out || !d_logits_) {
        return {model::Status::Error, "nemochonk: invalid row_logprobs arguments"};
    }
    if (top < 0 || top > moengine::kernels::kLogprobMaxTop) {
        return {model::Status::Error, "nemochonk: row_logprobs top out of range"};
    }
    const auto& m = model_.meta();
    if (logits_deferred_) {
        dense_linear(d_normed_, model_.output_weight(), d_logits_, last_T_);
        logits_deferred_ = false;
    }
    const size_t need_rows = static_cast<size_t>(n);
    if (need_rows > lp_cap_rows_) {
        dev_free(d_lp_picks_);
        dev_free(d_lp_out_);
        dev_free(d_lp_scr_);
        lp_cap_rows_ = 0;
        const size_t scr_floats = moengine::kernels::row_logprobs_scratch_floats(n, m.vocab_size);
        const size_t out_floats = need_rows * static_cast<size_t>(moengine::kernels::kLogprobStride);
        if (!dev_alloc(d_lp_picks_, need_rows) || !dev_alloc(d_lp_out_, out_floats) ||
            !dev_alloc(d_lp_scr_, scr_floats)) {
            dev_free(d_lp_picks_);
            dev_free(d_lp_out_);
            dev_free(d_lp_scr_);
            return {model::Status::Error, "nemochonk: row_logprobs scratch allocation failed"};
        }
        lp_cap_rows_ = need_rows;
    }
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    const size_t out_bytes = need_rows * static_cast<size_t>(moengine::kernels::kLogprobStride) * sizeof(float);
    if (cudaMemcpyAsync(d_lp_picks_, picks, need_rows * sizeof(int32_t), cudaMemcpyHostToDevice, cu) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: row_logprobs picks H2D failed"};
    }
    moengine::kernels::row_logprobs(d_logits_ + static_cast<size_t>(row0) * m.vocab_size, n, m.vocab_size,
                                    d_lp_picks_, top, d_lp_out_, d_lp_scr_, cu);
    if (cudaMemcpyAsync(out, d_lp_out_, out_bytes, cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
        cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: row_logprobs readback failed"};
    }
    return {};
}

void NemochonkSession::record_gdp_replay_body(bool full, int key) {
    const auto& m = model_.meta();
    const int q_dim = m.gdp_n_qk_heads * m.gdp_qk_head_dim;
    const int k_dim = m.gdp_n_qk_heads * m.gdp_num_householder * m.gdp_qk_head_dim;
    const int v_dim = m.gdp_n_v_heads * m.gdp_num_householder * m.gdp_v_head_dim;
    const int gdp_ch = q_dim + k_dim + v_dim;
    const size_t ssm_total = static_cast<size_t>(m.n_gdp) * m.gdp_n_v_heads * m.gdp_v_head_dim * m.gdp_qk_head_dim;
    if (full) {
        // Full window kept: commit the convolution histories from the recorded raw inputs and take the window SSM
        // state.
        const int T = key;
        for (const auto& bw : model_.blocks()) {
            if (bw.spec.mixer != load::MixerKind::Gdp) continue;
            const int idx = bw.spec.gdp_idx;
            float* conv_st = gdp_conv_state_ + static_cast<size_t>(idx) * gdp_ch * (m.gdp_conv_kernel - 1);
            const float* rec_in = gdp_rec_in_ + static_cast<size_t>(idx) * kMaxSpecWindow * gdp_ch;
            kernels::gdp_conv1d_state_from_inputs(conv_st, rec_in, T, gdp_ch, m.gdp_conv_kernel, stream_,
                                                  model_.bf16_conv_state());
        }
        cudaMemcpyAsync(gdp_ssm_state_, gdp_ssm_win_, ssm_total * sizeof(float), cudaMemcpyDeviceToDevice,
                        static_cast<cudaStream_t>(stream_));
        return;
    }
    // Partial (or batched / fallback) acceptance: replay the kept rows from this session's own recorded inputs.
    const int k = key;
    for (const auto& bw : model_.blocks()) {
        if (bw.spec.mixer != load::MixerKind::Gdp) continue;
        const int idx = bw.spec.gdp_idx;
        const size_t ssm_layer = static_cast<size_t>(m.gdp_n_v_heads) * m.gdp_v_head_dim * m.gdp_qk_head_dim;
        float* conv_st = gdp_conv_state_ + static_cast<size_t>(idx) * gdp_ch * (m.gdp_conv_kernel - 1);
        float* ssm_st = gdp_ssm_state_ + static_cast<size_t>(idx) * ssm_layer;
        const float* rec_in = gdp_rec_in_ + static_cast<size_t>(idx) * kMaxSpecWindow * gdp_ch;
        const float* rec_dec = gdp_rec_decay_ + static_cast<size_t>(idx) * kMaxSpecWindow * m.gdp_n_v_heads;
        const float* rec_beta =
            gdp_rec_beta_ + static_cast<size_t>(idx) * kMaxSpecWindow * m.gdp_n_v_heads * m.gdp_num_householder;
        kernels::gdp_conv1d_silu_replay(conv_st, rec_in, bw.gdp.conv_w, d_gdp_qkv_out_, k, gdp_ch, m.gdp_conv_kernel,
                                        true, stream_, model_.bf16_conv_state());
        const float* gdp_prep = nullptr;
        if (m.gdp_qk_head_dim == 128 && m.gdp_num_householder <= 4 && d_gdp_prep_) {
            kernels::gdp_prep(d_gdp_qkv_out_, rec_dec, rec_beta, bw.gdp.a_log, bw.gdp.dt_bias, d_gdp_prep_, k,
                              m.gdp_n_v_heads, m.gdp_qk_head_dim, m.gdp_v_head_dim, m.gdp_num_householder, stream_);
            gdp_prep = d_gdp_prep_;
        }
        kernels::gdp_recurrence(ssm_st, d_gdp_qkv_out_, rec_dec, rec_beta, bw.gdp.a_log, bw.gdp.dt_bias, d_gdp_y_, k,
                                m.gdp_n_v_heads, m.gdp_qk_head_dim, m.gdp_v_head_dim, m.gdp_num_householder, stream_,
                                nullptr, 0, gdp_prep, ssm_st);
    }
}


model::Result NemochonkSession::set_logit_bias(const float* bias) {
    if (!bias) {
        has_bias_ = false;
        return {};
    }
    const auto& m = model_.meta();
    const size_t bytes = static_cast<size_t>(m.vocab_size) * sizeof(float);
    if (!d_bias_ && !dev_alloc(d_bias_, static_cast<size_t>(m.vocab_size))) {
        return {model::Status::Error, "nemochonk: cudaMalloc failed for logit bias"};
    }
    if (cudaMemcpyAsync(d_bias_, bias, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream_)) !=
            cudaSuccess ||
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream_)) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: logit bias upload failed"};
    }
    has_bias_ = true;
    return {};
}

model::Result NemochonkSession::resample_row(int row, const float* bias, int32_t& token) {
    if (row < 0 || row >= last_T_ || !d_logits_) {
        return {model::Status::Error, "nemochonk: resample_row out of range"};
    }
    const auto& m = model_.meta();
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    const float* d_b = nullptr;
    if (bias) {
        const size_t bytes = static_cast<size_t>(m.vocab_size) * sizeof(float);
        if (!d_mask_ && !dev_alloc(d_mask_, static_cast<size_t>(m.vocab_size))) {
            return {model::Status::Error, "nemochonk: cudaMalloc failed for grammar mask"};
        }
        if (cudaMemcpyAsync(d_mask_, bias, bytes, cudaMemcpyHostToDevice, cu) != cudaSuccess) {
            return {model::Status::Error, "nemochonk: grammar mask upload failed"};
        }
        d_b = d_mask_;
    }
    moengine::kernels::SamplerParams sp = last_sampling_;
    sp.logit_bias = d_b;
    sp.counter = ++redraw_counter_;
    moengine::kernels::sample_tokens(d_logits_ + static_cast<size_t>(row) * m.vocab_size, 1, m.vocab_size, nullptr, 0, sp,
                                   d_pick_, stream_);
    if (cudaMemcpyAsync(h_router_ids_, d_pick_, sizeof(int32_t), cudaMemcpyDeviceToHost, cu) != cudaSuccess ||
        cudaStreamSynchronize(cu) != cudaSuccess) {
        return {model::Status::Error, "nemochonk: resample_row draw failed"};
    }
    token = h_router_ids_[0];
    return {};
}


}  // namespace moengine::models::nemochonk
