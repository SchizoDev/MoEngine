// src/models/hy4flash/session_moe.cpp - Hy4Session BF16 linear projections and hybrid CPU/VRAM NVFP4 LatentMoE dispatch.
#include "models/hy4flash/session_internal.hpp"

namespace moengine::models::hy4flash {

namespace {

inline void check_cu(cudaError_t e, const char* what, std::string& err) {
    if (e != cudaSuccess && err.empty()) {
        err = std::string("hy4flash: ") + what + " failed: " + cudaGetErrorString(e);
    }
}

inline void check_cb(cublasStatus_t st, const char* what, std::string& err) {
    if (st != CUBLAS_STATUS_SUCCESS && err.empty()) {
        err = std::string("hy4flash: ") + what + " failed (cublasStatus=" + std::to_string(static_cast<int>(st)) + ")";
    }
}

}  // namespace

void Hy4Session::bf16_linear(const float* x, const Bf16Matrix& w, float* y, int T) {
    if (T <= 0) return;
    if (T <= kMaxBatchRows && (w.cols % 2) == 0) {
        moengine::kernels::bf16_gemv_fp32_mmvf_multi(x, w.cols, w.data, y, w.rows, w.cols, w.rows, T, stream_);
        return;
    }
    if (T > kSubChunk) {
        // Slice large prompt chunks to the historical 512-token GEMM shapes: the dense projections stay bit-identical
        // to 512-token chunked prefill (cuBLAS tile/reduction selection depends on the row count).
        for (int off = 0; off < T; off += kSubChunk) {
            const int tn = std::min(kSubChunk, T - off);
            bf16_linear(x + static_cast<size_t>(off) * static_cast<size_t>(w.cols), w,
                        y + static_cast<size_t>(off) * static_cast<size_t>(w.rows), tn);
        }
        return;
    }
    // Prefill / larger batches: convert activations FP32 -> BF16 and run Blackwell BF16 Tensor Core GEMM (FP32 accum).
    hy4_f32_to_bf16(x, d_gemm_act_bf16_, static_cast<int64_t>(T) * w.cols, stream_);
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major Y[T, rows] = X[T, cols] @ W[rows, cols]^T
    // Col-major Y^T[rows, T] = W_col[cols, rows]^T @ X^T[cols, T]
    check_cb(cublasGemmEx(static_cast<cublasHandle_t>(cublas_), CUBLAS_OP_T, CUBLAS_OP_N,
                          w.rows, T, w.cols, &alpha,
                          w.data, CUDA_R_16BF, w.cols,
                          d_gemm_act_bf16_, CUDA_R_16BF, w.cols,
                          &beta, y, CUDA_R_32F, w.rows,
                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
             "cublasGemmEx", cuda_err_);
}

void Hy4Session::bf16_strided_batched(const float* a_htd, bool trans_a, const uint16_t* b_hmn, bool trans_b,
                                      int64_t stride_b, float* c_htn, int m_out, int n_tok, int k_in, int batch) {
    (void) trans_a;
    if (n_tok <= 0 || batch <= 0) return;
    const cublasHandle_t cb = static_cast<cublasHandle_t>(cublas_);
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    const float alpha = 1.0f, beta = 0.0f;
    const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int ldb = trans_b ? k_in : m_out;
    // A window's rows take a fixed-width (16-column) padded GEMM so a verify row's W_k/W_v output is bit-identical to
    // that row's own single-token decode (cuBLAS picks width-independent kernels for a fixed N).
    constexpr int kNpad = 16;
    if (n_tok > kSubChunk && d_dense_pack_) {
        // Row-tile large prompt chunks to the 512-row shapes of historical chunked prefill: gather each head's tile
        // into a contiguous [batch, tn, k] block, run the exact 512-row GEMM into a packed C tile, scatter it back.
        for (int off = 0; off < n_tok; off += kSubChunk) {
            const int tn = std::min(kSubChunk, n_tok - off);
            check_cu(cudaMemcpy2DAsync(d_dense_pack_, static_cast<size_t>(tn) * k_in * sizeof(float),
                                       a_htd + static_cast<size_t>(off) * static_cast<size_t>(k_in),
                                       static_cast<size_t>(n_tok) * k_in * sizeof(float),
                                       static_cast<size_t>(tn) * k_in * sizeof(float), static_cast<size_t>(batch),
                                       cudaMemcpyDeviceToDevice, cu),
                     "bf16_strided_batched gather", cuda_err_);
            if (tn <= kNpad && d_gemm_act_pad_ && d_gemm_c_pad_) {
                hy4_pad_f32_to_bf16(d_dense_pack_, d_gemm_act_pad_, batch, tn, k_in, kNpad, cu);
                check_cb(cublasGemmStridedBatchedEx(cb, op_b, CUBLAS_OP_N,
                                                    m_out, kNpad, k_in, &alpha,
                                                    b_hmn, CUDA_R_16BF, ldb, stride_b,
                                                    d_gemm_act_pad_, CUDA_R_16BF, k_in, static_cast<int64_t>(kNpad) * k_in,
                                                    &beta, d_gemm_c_pad_, CUDA_R_32F, m_out,
                                                    static_cast<int64_t>(kNpad) * m_out,
                                                    batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                         "cublasGemmStridedBatchedEx(pad)", cuda_err_);
                hy4_unpad_gemm_rows(d_gemm_c_pad_, d_dense_pack_, batch, tn, m_out, kNpad, cu);
            } else {
                hy4_f32_to_bf16(d_dense_pack_, d_gemm_act_bf16_,
                                static_cast<int64_t>(batch) * tn * k_in, cu);
                check_cb(cublasGemmStridedBatchedEx(cb, op_b, CUBLAS_OP_N,
                                                    m_out, tn, k_in, &alpha,
                                                    b_hmn, CUDA_R_16BF, ldb, stride_b,
                                                    d_gemm_act_bf16_, CUDA_R_16BF, k_in, static_cast<int64_t>(tn) * k_in,
                                                    &beta, d_dense_pack_, CUDA_R_32F, m_out,
                                                    static_cast<int64_t>(tn) * m_out,
                                                    batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                         "cublasGemmStridedBatchedEx(subchunk)", cuda_err_);
            }
            check_cu(cudaMemcpy2DAsync(c_htn + static_cast<size_t>(off) * static_cast<size_t>(m_out),
                                       static_cast<size_t>(n_tok) * m_out * sizeof(float),
                                       d_dense_pack_, static_cast<size_t>(tn) * m_out * sizeof(float),
                                       static_cast<size_t>(tn) * m_out * sizeof(float), static_cast<size_t>(batch),
                                       cudaMemcpyDeviceToDevice, cu),
                     "bf16_strided_batched scatter", cuda_err_);
        }
        return;
    }
    if (n_tok <= kNpad && d_gemm_act_pad_ && d_gemm_c_pad_) {
        hy4_pad_f32_to_bf16(a_htd, d_gemm_act_pad_, batch, n_tok, k_in, kNpad, cu);
        check_cb(cublasGemmStridedBatchedEx(cb, op_b, CUBLAS_OP_N,
                                            m_out, kNpad, k_in, &alpha,
                                            b_hmn, CUDA_R_16BF, ldb, stride_b,
                                            d_gemm_act_pad_, CUDA_R_16BF, k_in, static_cast<int64_t>(kNpad) * k_in,
                                            &beta, d_gemm_c_pad_, CUDA_R_32F, m_out, static_cast<int64_t>(kNpad) * m_out,
                                            batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                 "cublasGemmStridedBatchedEx(small)", cuda_err_);
        hy4_unpad_gemm_rows(d_gemm_c_pad_, c_htn, batch, n_tok, m_out, kNpad, cu);
        return;
    }
    // Converts A [batch, n_tok, k_in] FP32 -> BF16 into d_gemm_act_bf16_, then runs strided batched GEMM:
    // C^T[m_out, n_tok] = op(B) @ A^T[k_in, n_tok]
    hy4_f32_to_bf16(a_htd, d_gemm_act_bf16_, static_cast<int64_t>(batch) * n_tok * k_in, stream_);
    check_cb(cublasGemmStridedBatchedEx(cb, op_b, CUBLAS_OP_N,
                                        m_out, n_tok, k_in, &alpha,
                                        b_hmn, CUDA_R_16BF, ldb, stride_b,
                                        d_gemm_act_bf16_, CUDA_R_16BF, k_in, static_cast<int64_t>(n_tok) * k_in,
                                        &beta, c_htn, CUDA_R_32F, m_out, static_cast<int64_t>(n_tok) * m_out,
                                        batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
             "cublasGemmStridedBatchedEx", cuda_err_);
}

void Hy4Session::release_prefill_stage(bool reclaim_kv) {
    if (!prefill_stage_ptr_) return;
    auto& ps = *prefill_stage_ptr_;
    if (!ps.d_buf[0] && !ps.d_buf[1]) return;
    if (ps.copy_stream) {
        cudaStreamSynchronize(static_cast<cudaStream_t>(ps.copy_stream));  // sync-ok: teardown/reclaim before freeing staging VRAM
    }
    for (int b = 0; b < 2; ++b) {
        if (ps.compute_done_recorded[b] && ps.compute_done[b]) {
            cudaEventSynchronize(static_cast<cudaEvent_t>(ps.compute_done[b]));  // sync-ok: drain compute readers before freeing staging VRAM
        }
        if (ps.d_buf[b]) {
            cudaFree(ps.d_buf[b]);
            ps.d_buf[b] = nullptr;
        }
        ps.copy_done_recorded[b] = false;
        ps.compute_done_recorded[b] = false;
    }
    ps.buf_bytes = 0;
    ps.num_bufs = 0;
    ps.batch_cap = 0;
    if (reclaim_kv) {
        model_.reclaim_vram_from_kv();
    }
}

bool Hy4Session::run_prefill_experts_gpu(const LayerWeights& lw, int T) {
    if (!prefill_stage_ptr_ || !prefill_stage_ptr_->copy_stream) return false;
    auto& ps = *prefill_stage_ptr_;
    const Hy4Meta& m = model_.meta();
    const int K = m.num_experts_per_tok;
    const int latent = m.routed_expert_hidden_size;
    const int ff = m.moe_intermediate_size;
    const int E = m.n_routed_experts;
    const int moe_idx = lw.moe_idx;
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);
    cudaStream_t copy_cu = static_cast<cudaStream_t>(ps.copy_stream);
    const uint8_t* host_layer =
        model_.host_expert_arena() + static_cast<uint64_t>(moe_idx) * model_.host_expert_layer_bytes();
    const uint64_t blob_b = model_.host_expert_blob_bytes();

    bool lent = false;
    auto try_alloc_stage = [&](int bufs, int cap) -> bool {
        const uint64_t one_b = static_cast<uint64_t>(cap) * blob_b;
        const uint64_t tot_b = static_cast<uint64_t>(bufs) * one_b;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        const uint64_t need_headroom = tot_b + model_.vram_reserve();
        if (free_b < need_headroom) {
            if (model_.lend_vram_for_kv(need_headroom - free_b)) {
                lent = true;
            }
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < need_headroom) {
                (void) cudaGetLastError();
                return false;
            }
        }
        uint8_t* ptrs[2] = {nullptr, nullptr};
        for (int b = 0; b < bufs; ++b) {
            if (cudaMalloc(&ptrs[b], one_b) != cudaSuccess) {
                (void) cudaGetLastError();
                for (int k = 0; k < b; ++k) cudaFree(ptrs[k]);
                return false;
            }
        }
        for (int b = 0; b < bufs; ++b) ps.d_buf[b] = ptrs[b];
        ps.buf_bytes = one_b;
        ps.num_bufs = bufs;
        ps.batch_cap = cap;
        return true;
    };

    if (ps.num_bufs == 0 || ps.batch_cap <= 0 || ps.buf_bytes < static_cast<uint64_t>(ps.batch_cap) * blob_b) {
        release_prefill_stage(/*reclaim_kv=*/false);
        bool allocated = try_alloc_stage(2, Hy4PrefillStage::kDefaultBatch);
        if (!allocated) {
            allocated = try_alloc_stage(1, Hy4PrefillStage::kDefaultBatch) ||
                        try_alloc_stage(1, Hy4PrefillStage::kMinBatch);
            if (lent) {
                // Reclaim any excess VRAM lent during the failed larger tier attempt.
                model_.reclaim_vram_from_kv();
            }
        }
        if (!allocated) {
            return false;
        }
    }

    auto& sc = *moe_scratch_ptr_;
    auto& active = ps.active_scratch;
    active.clear();
    // Match the historical chunk boundary: a trailing partial 512-token chunk under 256 rows runs its routed
    // experts on the CPU pool (the old T >= 256 GPU-prompt threshold). Keeping that split makes the larger chunk
    // bit-identical to 512-token chunked prefill; the CPU rows overlap the GPU expert streaming on a joiner thread.
    int gpu_tok_limit = T;
    const int rem512 = T % kSubChunk;
    if (rem512 > 0 && rem512 < 256) gpu_tok_limit = T - rem512;
    sc.exp_counts.assign(static_cast<size_t>(E), 0);
    for (int t = 0; t < gpu_tok_limit; ++t) {
        for (int k = 0; k < K; ++k) {
            const int e = h_router_ids_[t * K + k];
            if (e >= 0 && e < E) ++sc.exp_counts[static_cast<size_t>(e)];
        }
    }
    for (int e = 0; e < E; ++e) {
        if (sc.exp_counts[static_cast<size_t>(e)] > 0) {
            active.push_back(e);
            sc.gpu_tok_lists[static_cast<size_t>(e)].clear();
            sc.gpu_pair_lists[static_cast<size_t>(e)].clear();
        }
    }
    for (int t = 0; t < gpu_tok_limit; ++t) {
        for (int k = 0; k < K; ++k) {
            const int p = t * K + k;
            const int e = h_router_ids_[p];
            if (e < 0 || e >= E) continue;
            sc.gpu_tok_lists[static_cast<size_t>(e)].push_back(t);
            sc.gpu_pair_lists[static_cast<size_t>(e)].push_back(p);
        }
    }

    // Trailing CPU rows: build standard ExpertPool jobs in expert-id order, then run them on a joiner thread while
    // the GPU streams its batches.
    const bool have_cpu_tail = gpu_tok_limit < T && cpu_pool_ptr_;
    int n_cpu_rows = 0;
    std::thread cpu_tail_thread;
    if (have_cpu_tail) {
        const auto& fmt = model_.cpu_expert_fmt();
        const size_t act_stride = (fmt.act_bytes + 63u) & ~63u;
        std::fill(sc.exp_counts.begin(), sc.exp_counts.end(), 0);
        for (int t = gpu_tok_limit; t < T; ++t)
            for (int k = 0; k < K; ++k) {
                const int e = h_router_ids_[t * K + k];
                if (e >= 0 && e < E) ++sc.exp_counts[static_cast<size_t>(e)];
            }
        std::fill(sc.eid_to_cpu.begin(), sc.eid_to_cpu.end(), -1);
        sc.cpu_jobs.clear();
        for (int e = 0; e < E; ++e) {
            const int cnt = sc.exp_counts[static_cast<size_t>(e)];
            if (cnt <= 0) continue;
            sc.eid_to_cpu[static_cast<size_t>(e)] = static_cast<int>(sc.cpu_jobs.size());
            CpuExpertJob j;
            j.expert_id = e;
            j.blob = host_layer + static_cast<uint64_t>(e) * blob_b;
            j.token_idx.reserve(static_cast<size_t>(cnt));
            j.pair_idx.reserve(static_cast<size_t>(cnt));
            sc.cpu_jobs.push_back(std::move(j));
        }
        std::fill_n(sc.tok_need_cpu.data(), T, static_cast<uint8_t>(0));
        for (int t = gpu_tok_limit; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                const int p = t * K + k;
                const int e = h_router_ids_[p];
                if (e < 0 || e >= E) continue;
                auto& cj = sc.cpu_jobs[static_cast<size_t>(sc.eid_to_cpu[static_cast<size_t>(e)])];
                cj.token_idx.push_back(t);
                cj.pair_idx.push_back(p);
            }
        }
        sc.pool_jobs.clear();
        for (const auto& cj : sc.cpu_jobs) {
            const size_t np = cj.pair_idx.size();
            for (size_t off = 0; off < np; off += moengine::kernels::cpu::MAXT) {
                moengine::kernels::cpu::ExpertJobMulti pj;
                pj.blob = cj.blob;
                pj.nt = static_cast<int>(std::min<size_t>(moengine::kernels::cpu::MAXT, np - off));
                for (int r = 0; r < pj.nt; ++r) {
                    const int tk = cj.token_idx[off + static_cast<size_t>(r)];
                    const int pr = cj.pair_idx[off + static_cast<size_t>(r)];
                    sc.tok_need_cpu[static_cast<size_t>(tk)] = 1;
                    pj.nact[r] = sc.act_buf.data() + static_cast<size_t>(tk) * act_stride;
                    h_cpu_pair_idx_[n_cpu_rows] = pr;
                    pj.out[r] = h_experts_out_ + static_cast<size_t>(n_cpu_rows) * static_cast<size_t>(latent);
                    ++n_cpu_rows;
                }
                sc.pool_jobs.push_back(pj);
            }
        }
        for (int t = gpu_tok_limit; t < T; ++t) {
            if (sc.tok_need_cpu[static_cast<size_t>(t)]) {
                moengine::kernels::cpu::native_quant_act(
                    fmt, h_latent_in_ + static_cast<size_t>(t) * static_cast<size_t>(latent),
                    sc.act_buf.data() + static_cast<size_t>(t) * act_stride);
            }
        }
        if (!sc.pool_jobs.empty()) {
            cpu_tail_thread = std::thread([this, &fmt, &sc]() {
                cpu_pool_ptr_->run_split_multi_native(fmt, sc.pool_jobs.data(), static_cast<int>(sc.pool_jobs.size()));
            });
        }
    }
    if (!active.empty()) {
        moengine::prefill::fp4::quantize_tokens(d_latent_in_, T, latent, latent, d_fp4_a4x_, d_fp4_gsx_, cu, /*two=*/true);
        const size_t gu_bytes = static_cast<size_t>(ff) * (static_cast<size_t>(latent) / 64u * 36u);
        const size_t down_off = 2u * gu_bytes;
        const size_t tail_off = down_off + static_cast<size_t>(latent) * (static_cast<size_t>(ff) / 64u * 36u);

        // Partition active experts into zero-copy VRAM-resident hits (from Hy4ExpertVramCache) and host-streamed
        // experts. Keeping resident experts off PCIe eliminates redundant H2D copies and lets their FP4 compute
        // overlap the very first H2D batch of non-resident experts.
        const auto& vcache = model_.expert_cache();
        const bool use_vcache = !model_.gpu_expert_tier_disabled() && vcache.active_slots() > 0 && vcache.vram_base();
        std::vector<int> resident_eids;
        std::vector<const uint8_t*> resident_ptrs;
        std::vector<int> stream_eids;
        resident_eids.reserve(active.size());
        resident_ptrs.reserve(active.size());
        stream_eids.reserve(active.size());
        for (int e : active) {
            const uint8_t* rp = use_vcache ? vcache.peek_raw(moe_idx, e) : nullptr;
            if (rp) {
                resident_eids.push_back(e);
                resident_ptrs.push_back(rp);
            } else {
                stream_eids.push_back(e);
            }
        }

        auto run_fp4_batch = [&](int n, int rows, int32_t* d_bounds, int32_t* d_ids, int32_t* d_dst_ids,
                                 unsigned long long* d_blobs) {
            moengine::prefill::fp4::plan_blocks(d_bounds, n, d_fp4_tile_off_, d_fp4_blk_off_, cu);
            const int64_t blocks = moengine::prefill::fp4::max_blocks(rows, n);

            moengine::prefill::fp4::Product p_gu;
            p_gu.n = n;
            p_gu.blobs = d_blobs;
            p_gu.w_off = 0;
            p_gu.w_rows = 2 * ff;
            p_gu.w_cols = latent;
            p_gu.a4 = d_fp4_a4x_;
            p_gu.gs = d_fp4_gsx_;
            p_gu.bounds = d_bounds;
            p_gu.blk_off = d_fp4_blk_off_;
            p_gu.blocks = blocks;
            p_gu.ids = d_ids;
            p_gu.tokens = T;
            p_gu.dst = d_fp4_h_;
            p_gu.ld_dst = ff;
            p_gu.swiglu = true;
            p_gu.tail_off = tail_off;
            p_gu.clamp_limit = m.swiglu_limit;
            p_gu.two = true;
            moengine::prefill::fp4::run(p_gu, cu);

            moengine::prefill::fp4::quantize(d_fp4_h_, nullptr, d_bounds, d_fp4_tile_off_, n, d_fp4_a4h_,
                                             d_fp4_gsh_, ff, ff, rows, cu, /*two=*/true);

            moengine::prefill::fp4::Product p_dn;
            p_dn.n = n;
            p_dn.blobs = d_blobs;
            p_dn.w_off = down_off;
            p_dn.w_rows = latent;
            p_dn.w_cols = ff;
            p_dn.a4 = d_fp4_a4h_;
            p_dn.gs = d_fp4_gsh_;
            p_dn.bounds = d_bounds;
            p_dn.tile_off = d_fp4_tile_off_;
            p_dn.blk_off = d_fp4_blk_off_;
            p_dn.blocks = blocks;
            p_dn.dst = d_experts_out_;
            p_dn.dst_ids = d_dst_ids;
            p_dn.ld_dst = latent;
            p_dn.two = true;
            moengine::prefill::fp4::run(p_dn, cu);
        };

        const int kBatch = ps.batch_cap;
        const int num_batches = stream_eids.empty()
                                    ? 0
                                    : static_cast<int>((stream_eids.size() + static_cast<size_t>(kBatch) - 1u) /
                                                       static_cast<size_t>(kBatch));
        struct BatchMeta {
            int n = 0;
            int rows = 0;
            int slot = 0;
        };
        auto issue_h2d_batch = [&](int b) -> BatchMeta {
            const size_t e0 = static_cast<size_t>(b) * static_cast<size_t>(kBatch);
            const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(kBatch), stream_eids.size() - e0));
            const int slot = (ps.num_bufs > 1) ? (b & 1) : 0;

            // Wait for prior H2D from this slot's pinned host metadata before overwriting on CPU.
            if (ps.copy_done_recorded[slot]) {
                cudaEventSynchronize(static_cast<cudaEvent_t>(ps.copy_done[slot]));  // sync-ok: ping-pong host metadata reuse
            }

            int32_t* h_bounds = ps.h_bounds[slot];
            int32_t* h_ids = ps.h_ids[slot];
            int32_t* h_dst_ids = ps.h_dst_ids[slot];
            unsigned long long* h_blobs = ps.h_blobs[slot];
            uint8_t* d_stage = ps.d_buf[slot];

            int rows = 0;
            h_bounds[0] = 0;
            for (int j = 0; j < n; ++j) {
                const int e = stream_eids[e0 + static_cast<size_t>(j)];
                const auto& tl = sc.gpu_tok_lists[static_cast<size_t>(e)];
                const auto& pl = sc.gpu_pair_lists[static_cast<size_t>(e)];
                const int cnt = static_cast<int>(tl.size());
                if (cnt > 0) {
                    std::memcpy(h_ids + rows, tl.data(), static_cast<size_t>(cnt) * sizeof(int32_t));
                    std::memcpy(h_dst_ids + rows, pl.data(), static_cast<size_t>(cnt) * sizeof(int32_t));
                    rows += cnt;
                }
                h_bounds[j + 1] = rows;
                h_blobs[j] = reinterpret_cast<unsigned long long>(d_stage + static_cast<size_t>(j) * blob_b);
            }
            if (rows <= 0) return {0, 0, slot};

            // Overlap PCIe H2D on copy_cu with Blackwell FP4 compute on cu via bidirectional events.
            if (ps.compute_done_recorded[slot]) {
                cudaStreamWaitEvent(copy_cu, static_cast<cudaEvent_t>(ps.compute_done[slot]), 0);
            }
            // Merge consecutive expert ids into one H2D copy (note: gaps from VRAM-resident skips split only at
            // resident boundaries, still merging all contiguous host runs).
            for (int j = 0; j < n;) {
                int j2 = j + 1;
                while (j2 < n && stream_eids[e0 + static_cast<size_t>(j2)] == stream_eids[e0 + static_cast<size_t>(j2 - 1)] + 1)
                    ++j2;
                const int e_first = stream_eids[e0 + static_cast<size_t>(j)];
                check_cu(cudaMemcpyAsync(d_stage + static_cast<size_t>(j) * blob_b,
                                         host_layer + static_cast<uint64_t>(e_first) * blob_b,
                                         static_cast<size_t>(j2 - j) * blob_b, cudaMemcpyHostToDevice, copy_cu),
                         "prefill expert blob H2D", cuda_err_);
                j = j2;
            }
            check_cu(cudaMemcpyAsync(ps.d_bounds[slot], h_bounds, static_cast<size_t>(n + 1) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, copy_cu), "prefill bounds H2D", cuda_err_);
            check_cu(cudaMemcpyAsync(ps.d_ids[slot], h_ids, static_cast<size_t>(rows) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, copy_cu), "prefill ids H2D", cuda_err_);
            check_cu(cudaMemcpyAsync(ps.d_dst_ids[slot], h_dst_ids, static_cast<size_t>(rows) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, copy_cu), "prefill dst_ids H2D", cuda_err_);
            check_cu(cudaMemcpyAsync(ps.d_blobs[slot], h_blobs, static_cast<size_t>(n) * sizeof(unsigned long long),
                                     cudaMemcpyHostToDevice, copy_cu), "prefill blobs H2D", cuda_err_);
            check_cu(cudaEventRecord(static_cast<cudaEvent_t>(ps.copy_done[slot]), copy_cu),
                     "prefill copy_done record", cuda_err_);
            ps.copy_done_recorded[slot] = true;
            return {n, rows, slot};
        };

        // Pre-issue stream batch 0 BEFORE running zero-copy VRAM-resident experts on `cu`, so PCIe DMA overlaps the
        // resident experts' FP4 Tensor Core compute immediately.
        BatchMeta cur{};
        if (num_batches > 0) {
            cur = issue_h2d_batch(0);
        }

        if (!resident_eids.empty()) {
            model_.sync_dma_on_compute(cu);
            const int rn = static_cast<int>(resident_eids.size());
            int rrows = 0;
            h_gpu_bounds_[0] = 0;
            for (int j = 0; j < rn; ++j) {
                const int e = resident_eids[static_cast<size_t>(j)];
                const auto& tl = sc.gpu_tok_lists[static_cast<size_t>(e)];
                const auto& pl = sc.gpu_pair_lists[static_cast<size_t>(e)];
                const int cnt = static_cast<int>(tl.size());
                if (cnt > 0) {
                    std::memcpy(h_gpu_ids_ + rrows, tl.data(), static_cast<size_t>(cnt) * sizeof(int32_t));
                    std::memcpy(h_gpu_dst_ids_ + rrows, pl.data(), static_cast<size_t>(cnt) * sizeof(int32_t));
                    rrows += cnt;
                }
                h_gpu_bounds_[j + 1] = rrows;
                h_gpu_blobs_[j] = reinterpret_cast<unsigned long long>(resident_ptrs[static_cast<size_t>(j)]);
            }
            if (rrows > 0) {
                check_cu(cudaMemcpyAsync(d_fp4_bounds_, h_gpu_bounds_, static_cast<size_t>(rn + 1) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, cu), "resident bounds H2D", cuda_err_);
                check_cu(cudaMemcpyAsync(d_fp4_ids_, h_gpu_ids_, static_cast<size_t>(rrows) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, cu), "resident ids H2D", cuda_err_);
                check_cu(cudaMemcpyAsync(d_fp4_dst_ids_, h_gpu_dst_ids_, static_cast<size_t>(rrows) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, cu), "resident dst_ids H2D", cuda_err_);
                check_cu(cudaMemcpyAsync(d_fp4_blobs_, h_gpu_blobs_, static_cast<size_t>(rn) * sizeof(unsigned long long),
                                         cudaMemcpyHostToDevice, cu), "resident blobs H2D", cuda_err_);
                run_fp4_batch(rn, rrows, d_fp4_bounds_, d_fp4_ids_, d_fp4_dst_ids_, d_fp4_blobs_);
            }
        }

        for (int b = 0; b < num_batches; ++b) {
            BatchMeta next{};
            const bool prefetch_next = (ps.num_bufs > 1) && (b + 1 < num_batches);
            if (prefetch_next) {
                next = issue_h2d_batch(b + 1);
            }
            if (cur.rows > 0) {
                cudaStreamWaitEvent(cu, static_cast<cudaEvent_t>(ps.copy_done[cur.slot]), 0);
                run_fp4_batch(cur.n, cur.rows, ps.d_bounds[cur.slot], ps.d_ids[cur.slot], ps.d_dst_ids[cur.slot],
                              ps.d_blobs[cur.slot]);
                cudaEventRecord(static_cast<cudaEvent_t>(ps.compute_done[cur.slot]), cu);
                ps.compute_done_recorded[cur.slot] = true;
            }
            if (b + 1 < num_batches) {
                cur = prefetch_next ? next : issue_h2d_batch(b + 1);
            }
        }
        model_.mark_compute_read(cu);
    }
    if (cpu_tail_thread.joinable()) cpu_tail_thread.join();
    if (n_cpu_rows > 0) {
        const size_t need_floats = static_cast<size_t>(n_cpu_rows) * static_cast<size_t>(latent);
        const size_t cap_floats = static_cast<size_t>(chunk_cap()) * static_cast<size_t>(K) *
                                  static_cast<size_t>(m.moe_intermediate_size);
        if (d_fp4_h_ && d_cpu_pair_idx_ && need_floats <= cap_floats) {
            check_cu(cudaMemcpyAsync(d_fp4_h_, h_experts_out_, need_floats * sizeof(float), cudaMemcpyHostToDevice, cu),
                     "prefill cpu_out H2D", cuda_err_);
            check_cu(cudaMemcpyAsync(d_cpu_pair_idx_, h_cpu_pair_idx_,
                                     static_cast<size_t>(n_cpu_rows) * sizeof(int32_t), cudaMemcpyHostToDevice, cu),
                     "prefill cpu_pair_idx H2D", cuda_err_);
            hy4_moe_scatter_rows_f32(d_fp4_h_, d_cpu_pair_idx_, d_experts_out_, n_cpu_rows, latent, cu);
        } else {
            for (int r = 0; r < n_cpu_rows; ++r) {
                const int p = h_cpu_pair_idx_[r];
                if (p < 0) continue;
                check_cu(cudaMemcpyAsync(d_experts_out_ + static_cast<size_t>(p) * latent,
                                         h_experts_out_ + static_cast<size_t>(r) * latent,
                                         static_cast<size_t>(latent) * sizeof(float), cudaMemcpyHostToDevice, cu),
                         "prefill cpu_row H2D", cuda_err_);
            }
        }
    }
    return true;
}

void Hy4Session::run_moe_experts(const LayerWeights& lw, int T) {
    const Hy4Meta& m = model_.meta();
    const int K = m.num_experts_per_tok;
    const int latent = m.routed_expert_hidden_size;
    const int ff = m.moe_intermediate_size;
    const int E = m.n_routed_experts;
    const int moe_idx = lw.moe_idx;
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);

    // 1. Copy latent_in and router_ids to pinned host asynchronously and record d2h_ev_ BEFORE shared_experts!
    check_cu(cudaMemcpyAsync(h_latent_in_, d_latent_in_, static_cast<size_t>(T) * latent * sizeof(float),
                             cudaMemcpyDeviceToHost, cu), "moe latent_in D2H", cuda_err_);
    check_cu(cudaMemcpyAsync(h_router_ids_, d_router_ids_, static_cast<size_t>(T) * K * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, cu), "moe router_ids D2H", cuda_err_);
    check_cu(cudaEventRecord(static_cast<cudaEvent_t>(d2h_ev_), cu), "moe d2h_ev record", cuda_err_);

    // 2. Queue GPU shared_experts FFN right here on `stream_` so it overlaps with CPU routed expert execution!
    bf16_linear(d_normed_, lw.moe.shared_gate, d_dense_gate_, T);
    bf16_linear(d_normed_, lw.moe.shared_up, d_dense_up_, T);
    hy4_swiglu_unclamped(d_dense_gate_, d_dense_up_, d_dense_h_, T, ff * m.n_shared_experts, cu);
    bf16_linear(d_dense_h_, lw.moe.shared_down, d_shared_out_, T);

    // Wait ONLY for latent_in + router_ids D2H (not for shared_experts!).
    check_cu(cudaEventSynchronize(static_cast<cudaEvent_t>(d2h_ev_)), "moe d2h_ev sync", cuda_err_);

    // 2b. Prompt chunks (T >= 256): stream every routed expert's NVFP4 blob to VRAM in double-buffered batches and run the
    //     Blackwell FP4 Tensor Core path for all rows, instead of CPU AVX-VNNI per-token expert GEMMs (prefill bottleneck).
    if (T >= 256 && model_.host_expert_arena() && model_.host_expert_blob_bytes() > 0 && run_prefill_experts_gpu(lw, T)) {
        hy4_moe_combine_f32(d_experts_out_, d_router_w_, d_latent_out_, T, K, latent, cu);
        bf16_linear(d_latent_out_, lw.moe.latent_up, d_sub_out_, T);
        hy4_add_f32(d_sub_out_, d_shared_out_, d_sub_out_, static_cast<int64_t>(T) * m.hidden_size, cu);
        if (lw.moe.combine_out_norm) {
            hy4_rms_norm_bf16w(d_sub_out_, lw.moe.combine_out_norm, d_sub_out_, T, m.hidden_size, m.rms_norm_eps, cu);
        }
        return;
    }

    // 3. Partition routed (t, k) pairs into VRAM-cached hits, PCIe-fetched misses (non-evicting scratch, GPU FP4),
    //    and remaining RAM misses (CPU AVX-VNNI). The fetch stream runs beside the CPU pool, adding PCIe bandwidth
    //    to the DDR5 path and prioritizing experts shared by multiple rows (a DFly verify window).
    auto& vcache = model_.expert_cache();
    const uint8_t* host_layer = model_.host_expert_arena() + static_cast<uint64_t>(moe_idx) * model_.host_expert_layer_bytes();
    const uint64_t blob_b = model_.host_expert_blob_bytes();

    auto& sc = *moe_scratch_ptr_;
    std::fill(sc.exp_counts.begin(), sc.exp_counts.end(), 0);
    std::fill(sc.eid_to_cpu.begin(), sc.eid_to_cpu.end(), -1);
    std::fill(sc.eid_to_gpu.begin(), sc.eid_to_gpu.end(), -1);
    sc.cpu_jobs.clear();
    sc.gpu_eids.clear();
    sc.promo_candidates.clear();
    sc.fetch_cands.clear();

    for (int i = 0; i < T * K; ++i) {
        const int e = h_router_ids_[i];
        if (e >= 0 && e < E) ++sc.exp_counts[static_cast<size_t>(e)];
    }

    int gpu_hit_count = 0;
    for (int e = 0; e < E; ++e) {
        const int cnt = sc.exp_counts[static_cast<size_t>(e)];
        if (cnt == 0) continue;
        if (const uint8_t* vptr = vcache.peek(moe_idx, e)) {
            const int gi = static_cast<int>(sc.gpu_eids.size());
            sc.eid_to_gpu[static_cast<size_t>(e)] = gi;
            sc.gpu_eids.push_back(e);
            h_gpu_blobs_[gi] = reinterpret_cast<unsigned long long>(vptr);
            sc.gpu_tok_lists[static_cast<size_t>(gi)].clear();
            sc.gpu_pair_lists[static_cast<size_t>(gi)].clear();
            ++gpu_hit_count;
        } else {
            sc.fetch_cands.push_back({vcache.heat(moe_idx, e), cnt, e});
        }
    }

    Hy4FetchScratch* fs = fetch_scratch_ptr_;
    const bool fetch_ok = fs && fs->buf && fs->slots > 0 && fs->copy_stream && fs->copy_ev && fs->release_ev &&
                          !model_.gpu_expert_tier_disabled();
    int n_fetch = 0;
    bool fetch_issued = false;
    if (fetch_ok && !sc.fetch_cands.empty()) {
        // PCIe fetch only pays for experts shared by multiple rows (a DFly verify window or batched window): one
        // transfer then serves every row, while cold single-row misses stay on the CPU (a fetch is slower per byte
        // than the CPU pool and the GPU FP4 product pads each expert to a full 64-row tile).
        sc.fetch_order.clear();
        for (int i = 0; i < static_cast<int>(sc.fetch_cands.size()); ++i) {
            if (sc.fetch_cands[static_cast<size_t>(i)].cnt >= 2) sc.fetch_order.push_back(i);
        }
        std::sort(sc.fetch_order.begin(), sc.fetch_order.end(), [&](int ia, int ib) {
            const FetchCand& a = sc.fetch_cands[static_cast<size_t>(ia)];
            const FetchCand& b = sc.fetch_cands[static_cast<size_t>(ib)];
            if (a.cnt != b.cnt) return a.cnt > b.cnt;
            if (a.heat != b.heat) return a.heat > b.heat;
            return a.e < b.e;
        });
        const int eligible = static_cast<int>(sc.fetch_order.size());
        const int regime = bus_regime(T);
        n_fetch = adaptive_bus_count(eligible, fs->bus_share[regime]);
        n_fetch = std::min(n_fetch, std::min(fs->slots, eligible));
        if (eligible == 1 && fs->bus_share[regime] <= 0.55f) n_fetch = 0;
        for (int i = 0; i < n_fetch; ++i) {
            const int e = sc.fetch_cands[static_cast<size_t>(sc.fetch_order[static_cast<size_t>(i)])].e;
            const uint16_t freq = vcache.note_fetch(moe_idx, e);
            if (vcache.active_slots() > 0 && freq >= 2u) {
                sc.promo_candidates.push_back({freq, e});
            }
            const int gi = static_cast<int>(sc.gpu_eids.size());
            sc.eid_to_gpu[static_cast<size_t>(e)] = gi;
            sc.gpu_eids.push_back(e);
            sc.gpu_tok_lists[static_cast<size_t>(gi)].clear();
            sc.gpu_pair_lists[static_cast<size_t>(gi)].clear();
        }
        if (n_fetch > 0) fetch_issued = true;
    }

    // Remaining misses stay on the CPU pool; hot ones feed the frequency-gated VRAM promotion. Kept in expert-id
    // order (the order the cache-off CPU path always used) so verify windows stay width-invariant.
    for (const FetchCand& fc : sc.fetch_cands) {
        if (sc.eid_to_gpu[static_cast<size_t>(fc.e)] >= 0) continue;
        const uint16_t freq = vcache.note_miss(moe_idx, fc.e);
        if (vcache.active_slots() > 0 && freq >= 2u) {
            sc.promo_candidates.push_back({freq, fc.e});
        }
        sc.eid_to_cpu[static_cast<size_t>(fc.e)] = static_cast<int>(sc.cpu_jobs.size());
        CpuExpertJob j;
        j.expert_id = fc.e;
        j.blob = host_layer + static_cast<uint64_t>(fc.e) * blob_b;
        j.token_idx.reserve(static_cast<size_t>(fc.cnt));
        j.pair_idx.reserve(static_cast<size_t>(fc.cnt));
        sc.cpu_jobs.push_back(std::move(j));
    }

    // Populate GPU grouped pairs & CPU jobs
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            const int p = t * K + k;
            const int e = h_router_ids_[p];
            if (e < 0 || e >= E) continue;
            const int gi = sc.eid_to_gpu[static_cast<size_t>(e)];
            if (gi >= 0) {
                sc.gpu_tok_lists[static_cast<size_t>(gi)].push_back(t);
                sc.gpu_pair_lists[static_cast<size_t>(gi)].push_back(p);
            } else {
                auto& cj = sc.cpu_jobs[static_cast<size_t>(sc.eid_to_cpu[static_cast<size_t>(e)])];
                cj.token_idx.push_back(t);
                cj.pair_idx.push_back(p);
            }
        }
    }

    const int ng = static_cast<int>(sc.gpu_eids.size());
    const int ng_hits = gpu_hit_count;
    const int ng_fetch = ng - ng_hits;

    // 4. Build lock-free ExpertPool jobs and start background CPU workers IMMEDIATELY (overlapped with GPU FP4 + shared_experts!).
    const int topk = std::max(1, K);
    const int max_pairs = chunk_cap() * topk;
    bool cpu_in_flight = false;
    int n_cpu_rows = 0;
    if (!sc.cpu_jobs.empty() && cpu_pool_ptr_) {
        const auto& fmt = model_.cpu_expert_fmt();
        const size_t act_stride = (fmt.act_bytes + 63u) & ~63u;
        std::fill_n(sc.tok_need_cpu.data(), T, static_cast<uint8_t>(0));
        sc.pool_jobs.clear();
        for (const auto& cj : sc.cpu_jobs) {
            const size_t np = cj.pair_idx.size();
            for (size_t off = 0; off < np; off += moengine::kernels::cpu::MAXT) {
                moengine::kernels::cpu::ExpertJobMulti pj;
                pj.blob = cj.blob;
                pj.nt = static_cast<int>(std::min<size_t>(moengine::kernels::cpu::MAXT, np - off));
                for (int r = 0; r < pj.nt; ++r) {
                    const int tk = cj.token_idx[off + static_cast<size_t>(r)];
                    const int pr = cj.pair_idx[off + static_cast<size_t>(r)];
                    sc.tok_need_cpu[static_cast<size_t>(tk)] = 1;
                    pj.nact[r] = sc.act_buf.data() + static_cast<size_t>(tk) * act_stride;
                    if (ng > 0 && n_cpu_rows < max_pairs) {
                        h_cpu_pair_idx_[n_cpu_rows] = pr;
                        pj.out[r] = h_experts_out_ + static_cast<size_t>(n_cpu_rows) * static_cast<size_t>(latent);
                        ++n_cpu_rows;
                    } else {
                        pj.out[r] = h_experts_out_ + static_cast<size_t>(pr) * static_cast<size_t>(latent);
                    }
                }
                sc.pool_jobs.push_back(pj);
            }
        }
        for (int t = 0; t < T; ++t) {
            if (sc.tok_need_cpu[static_cast<size_t>(t)]) {
                moengine::kernels::cpu::native_quant_act(
                    fmt, h_latent_in_ + static_cast<size_t>(t) * static_cast<size_t>(latent),
                    sc.act_buf.data() + static_cast<size_t>(t) * act_stride);
            }
        }
        if (!sc.pool_jobs.empty()) {
            // Note: for large prefill (pool_jobs.size() > kMaxSplitMulti), start_split_multi_native runs synchronously
            // and returns false; for decode (<= 96 jobs), it publishes immediately and returns true so GPU FP4 overlaps!
            if (sc.pool_jobs.size() <= static_cast<size_t>(moengine::kernels::cpu::ExpertPool::kMaxSplitMulti)) {
                cpu_in_flight = cpu_pool_ptr_->start_split_multi_native(
                    fmt, sc.pool_jobs.data(), static_cast<int>(sc.pool_jobs.size()));
            }
        }
    }

    // 4b. Launch GPU experts on Blackwell FP4 Tensor Cores (`two = true`, 8-bit dual-FP4 accuracy, `clamp_limit = 10.0f`).
    //     The cached-hit group runs immediately (overlapping the CPU pool); the PCIe-fetched group waits only for its
    //     own copy event, so cached hits are never delayed by the bus.
    if (ng > 0) {
        const size_t gu_bytes = static_cast<size_t>(ff) * (static_cast<size_t>(latent) / 64u * 36u);
        const size_t down_off = 2u * gu_bytes;
        const size_t tail_off = down_off + static_cast<size_t>(latent) * (static_cast<size_t>(ff) / 64u * 36u);
        moengine::prefill::fp4::quantize_tokens(d_latent_in_, T, latent, latent, d_fp4_a4x_, d_fp4_gsx_, cu, /*two=*/true);

        auto run_gpu_group = [&](int gi0, int n_grp, int32_t* hb, int32_t* hids, int32_t* hdst,
                                 unsigned long long* hblobs, int32_t* dbounds, int32_t* dtile, int32_t* dblk,
                                 int32_t* dids, int32_t* ddst, unsigned long long* dblobs) {
            if (n_grp <= 0) return;
            int rows = 0;
            hb[0] = 0;
            for (int j = 0; j < n_grp; ++j) {
                const int gi = gi0 + j;
                const auto& tl = sc.gpu_tok_lists[static_cast<size_t>(gi)];
                const auto& pl = sc.gpu_pair_lists[static_cast<size_t>(gi)];
                const int cnt = static_cast<int>(tl.size());
                if (cnt > 0) {
                    std::memcpy(hids + rows, tl.data(), static_cast<size_t>(cnt) * sizeof(int32_t));
                    std::memcpy(hdst + rows, pl.data(), static_cast<size_t>(cnt) * sizeof(int32_t));
                    rows += cnt;
                }
                hb[j + 1] = rows;
            }
            if (rows <= 0) return;
            check_cu(cudaMemcpyAsync(dblobs, hblobs, static_cast<size_t>(n_grp) * sizeof(unsigned long long),
                                     cudaMemcpyHostToDevice, cu), "gpu_group blobs H2D", cuda_err_);
            check_cu(cudaMemcpyAsync(dbounds, hb, static_cast<size_t>(n_grp + 1) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, cu), "gpu_group bounds H2D", cuda_err_);
            check_cu(cudaMemcpyAsync(dids, hids, static_cast<size_t>(rows) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, cu), "gpu_group ids H2D", cuda_err_);
            check_cu(cudaMemcpyAsync(ddst, hdst, static_cast<size_t>(rows) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, cu), "gpu_group dst H2D", cuda_err_);
            moengine::prefill::fp4::plan_blocks(dbounds, n_grp, dtile, dblk, cu);
            const int64_t blocks = moengine::prefill::fp4::max_blocks(rows, n_grp);
            moengine::prefill::fp4::Product p_gu;
            p_gu.n = n_grp;
            p_gu.blobs = dblobs;
            p_gu.w_off = 0;
            p_gu.w_rows = 2 * ff;
            p_gu.w_cols = latent;
            p_gu.a4 = d_fp4_a4x_;
            p_gu.gs = d_fp4_gsx_;
            p_gu.bounds = dbounds;
            p_gu.blk_off = dblk;
            p_gu.blocks = blocks;
            p_gu.ids = dids;
            p_gu.tokens = T;
            p_gu.dst = d_fp4_h_;
            p_gu.ld_dst = ff;
            p_gu.swiglu = true;
            p_gu.tail_off = tail_off;
            p_gu.clamp_limit = m.swiglu_limit;
            p_gu.two = true;
            moengine::prefill::fp4::run(p_gu, cu);
            moengine::prefill::fp4::quantize(d_fp4_h_, nullptr, dbounds, dtile, n_grp, d_fp4_a4h_, d_fp4_gsh_,
                                             ff, ff, rows, cu, /*two=*/true);
            moengine::prefill::fp4::Product p_dn;
            p_dn.n = n_grp;
            p_dn.blobs = dblobs;
            p_dn.w_off = down_off;
            p_dn.w_rows = latent;
            p_dn.w_cols = ff;
            p_dn.a4 = d_fp4_a4h_;
            p_dn.gs = d_fp4_gsh_;
            p_dn.bounds = dbounds;
            p_dn.tile_off = dtile;
            p_dn.blk_off = dblk;
            p_dn.blocks = blocks;
            p_dn.dst = d_experts_out_;
            p_dn.dst_ids = ddst;
            p_dn.ld_dst = latent;
            p_dn.two = true;
            moengine::prefill::fp4::run(p_dn, cu);
        };

        run_gpu_group(0, ng_hits, h_gpu_bounds_, h_gpu_ids_, h_gpu_dst_ids_, h_gpu_blobs_,
                      d_fp4_bounds_, d_fp4_tile_off_, d_fp4_blk_off_, d_fp4_ids_, d_fp4_dst_ids_, d_fp4_blobs_);

        if (ng_fetch > 0) {
            // The cached-hit group is already queued, so the copy engine is free for the miss blobs: issuing them now
            // keeps the preceding tiny metadata H2D copies off the fetch copies' critical path.
            cudaStream_t copy_cu = static_cast<cudaStream_t>(fs->copy_stream);
            if (fs->released) {
                cudaStreamWaitEvent(copy_cu, static_cast<cudaEvent_t>(fs->release_ev), 0);
                fs->released = false;
            }
            for (int j = 0; j < ng_fetch; ++j) {
                const int e = sc.gpu_eids[static_cast<size_t>(ng_hits + j)];
                uint8_t* dst = fs->buf + static_cast<uint64_t>(j) * fs->slot_bytes;
                h_gpu_blobs2_[j] = reinterpret_cast<unsigned long long>(dst);
                check_cu(cudaMemcpyAsync(dst, host_layer + static_cast<uint64_t>(e) * blob_b, static_cast<size_t>(blob_b),
                                         cudaMemcpyHostToDevice, copy_cu), "fetch expert blob H2D", cuda_err_);
            }
            check_cu(cudaEventRecord(static_cast<cudaEvent_t>(fs->copy_ev), copy_cu), "fetch copy_ev record", cuda_err_);
            (void) cudaStreamQuery(copy_cu);  // submit the copies now: the driver can hold queued work until a query
            check_cu(cudaStreamWaitEvent(cu, static_cast<cudaEvent_t>(fs->copy_ev), 0), "fetch wait copy_ev", cuda_err_);
            run_gpu_group(ng_hits, ng_fetch, h_gpu_bounds2_, h_gpu_ids2_, h_gpu_dst_ids2_, h_gpu_blobs2_,
                          d_fp4_bounds2_, d_fp4_tile2_, d_fp4_blk2_, d_fp4_ids2_, d_fp4_dst_ids2_, d_fp4_blobs2_);
            cudaEventRecord(static_cast<cudaEvent_t>(fs->release_ev), cu);
            fs->released = true;
        }

        model_.mark_compute_read(cu);
    }

    // 4c. Frequency-gated async PCIe H2D promotion (max 1/layer/step, only if strictly hotter than victim -> zero thrashing!).
    if (!sc.promo_candidates.empty()) {
        auto best = std::max_element(sc.promo_candidates.begin(), sc.promo_candidates.end(),
                                     [](const auto& a, const auto& b) { return a.first < b.first; });
        if (best != sc.promo_candidates.end()) {
            model_.promote_expert_async(moe_idx, best->second);
        }
    }

    // 5. Join lock-free ExpertPool (or run large prefill batch) and H2D copy CPU outputs into d_experts_out_.
    if (!sc.cpu_jobs.empty() && cpu_pool_ptr_) {
        if (cpu_in_flight) {
            cpu_pool_ptr_->finish_split_multi_native();
        } else if (!sc.pool_jobs.empty()) {
            cpu_pool_ptr_->run_split_multi_native(model_.cpu_expert_fmt(), sc.pool_jobs.data(),
                                                  static_cast<int>(sc.pool_jobs.size()));
        }
        if (fetch_issued && fs) {
            // Learn the PCIe-vs-CPU split: if either the bus copies or the fetched group's GPU product are still
            // running when the CPU share finishes, the bus path took too much; if both already finished, give it a
            // larger share next time.
            const int regime = bus_regime(T);
            cudaError_t q_copy = cudaEventQuery(static_cast<cudaEvent_t>(fs->copy_ev));
            const bool copy_busy = (q_copy == cudaErrorNotReady);
            if (q_copy != cudaSuccess) (void) cudaGetLastError();
            bool gpu_busy = false;
            if (fs->released) {
                cudaError_t q_gpu = cudaEventQuery(static_cast<cudaEvent_t>(fs->release_ev));
                gpu_busy = (q_gpu == cudaErrorNotReady);
                if (q_gpu != cudaSuccess) (void) cudaGetLastError();
            }
            const bool bus_busy = copy_busy || gpu_busy;
            fs->bus_share[regime] = update_bus_share(fs->bus_share[regime], bus_busy, fs->observations[regime]++);
        }
        // Copy CPU-computed pair rows back into d_experts_out_.
        if (ng == 0) {
            check_cu(cudaMemcpyAsync(d_experts_out_, h_experts_out_,
                                     static_cast<size_t>(T) * K * latent * sizeof(float), cudaMemcpyHostToDevice, cu),
                     "moe cpu_out H2D", cuda_err_);
        } else if (n_cpu_rows > 0) {
            const size_t cap_floats = static_cast<size_t>(chunk_cap()) * static_cast<size_t>(topk) * static_cast<size_t>(ff);
            const size_t need_floats = static_cast<size_t>(n_cpu_rows) * static_cast<size_t>(latent);
            if (d_fp4_h_ && d_cpu_pair_idx_ && need_floats <= cap_floats) {
                check_cu(cudaMemcpyAsync(d_fp4_h_, h_experts_out_, need_floats * sizeof(float), cudaMemcpyHostToDevice, cu),
                         "moe cpu_out scatter H2D", cuda_err_);
                check_cu(cudaMemcpyAsync(d_cpu_pair_idx_, h_cpu_pair_idx_,
                                         static_cast<size_t>(n_cpu_rows) * sizeof(int32_t), cudaMemcpyHostToDevice, cu),
                         "moe cpu_pair_idx H2D", cuda_err_);
                hy4_moe_scatter_rows_f32(d_fp4_h_, d_cpu_pair_idx_, d_experts_out_, n_cpu_rows, latent, cu);
            } else {
                for (int r = 0; r < n_cpu_rows; ++r) {
                    const int p = h_cpu_pair_idx_[r];
                    if (p < 0) continue;
                    check_cu(cudaMemcpyAsync(d_experts_out_ + static_cast<size_t>(p) * latent,
                                             h_experts_out_ + static_cast<size_t>(r) * latent,
                                             static_cast<size_t>(latent) * sizeof(float), cudaMemcpyHostToDevice, cu),
                             "moe cpu_row H2D", cuda_err_);
                }
            }
        }
    }

    // 6. Weighted combine -> routed_expert_up_proj -> + shared_experts -> combine_output_norm.
    hy4_moe_combine_f32(d_experts_out_, d_router_w_, d_latent_out_, T, K, latent, cu);
    bf16_linear(d_latent_out_, lw.moe.latent_up, d_sub_out_, T);
    hy4_add_f32(d_sub_out_, d_shared_out_, d_sub_out_, static_cast<int64_t>(T) * m.hidden_size, cu);
    if (lw.moe.combine_out_norm) {
        hy4_rms_norm_bf16w(d_sub_out_, lw.moe.combine_out_norm, d_sub_out_, T, m.hidden_size, m.rms_norm_eps, cu);
    }
}


}  // namespace moengine::models::hy4flash
