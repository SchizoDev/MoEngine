// src/models/inkling2/session_moe.cpp - InklingSession verbatim BF16 projections and hybrid GPU/CPU NVFP4+MXFP8 MoE.
// Authored by Gemini (Antigravity); faithful to official vLLM Inkling2MoE (SiTU softcaps 4.0 / 25.0).
#include "models/inkling2/session_internal.hpp"
#include "moengine/platform/compiler.hpp"
#include <algorithm>
#include "moengine/safetensors/quant_pack.hpp"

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

}  // namespace

void InklingSession::bf16_linear(const float* x, const Bf16Matrix& w, float* y, int T) {
    if (T <= 0) return;
    // Decode & small batches: width-invariant 128-bit vectorized BF16 GEMV (T=1 bit-identical to T=kMaxBatchRows).
    if (T <= kMaxBatchRows) {
        if ((w.cols & 7) == 0 &&
            ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w.data)) & 15u) == 0u) {
            kernels::bf16_f32_gemv_batch(x, w.data, y, w.cols, w.rows, T, stream_);
            return;
        }
        if ((w.cols % 2) == 0) {
            moengine::kernels::bf16_gemv_fp32_mmvf_multi(x, w.cols, w.data, y, w.rows, w.cols, w.rows, T, stream_);
            return;
        }
    }
    if (T > kSubChunk) {
        for (int off = 0; off < T; off += kSubChunk) {
            const int tn = std::min(kSubChunk, T - off);
            bf16_linear(x + static_cast<size_t>(off) * static_cast<size_t>(w.cols), w,
                        y + static_cast<size_t>(off) * static_cast<size_t>(w.rows), tn);
        }
        return;
    }
    // Prefill: Blackwell BF16->FP32 Tensor Core GEMM via cuBLAS.
    bf16_linear_tc(x, w, y, T);
}

void InklingSession::bf16_linear_tc(const float* x, const Bf16Matrix& w, float* y, int T) {
    if (T <= 0) return;
    kernels::f32_to_bf16(x, d_gemm_act_bf16_, static_cast<int64_t>(T) * w.cols, stream_);
    const float alpha = 1.0f, beta = 0.0f;
    auto cb = static_cast<cublasHandle_t>(cublas_);
    check_cb(cublasSetStream(cb, static_cast<cudaStream_t>(stream_)), "cublasSetStream", cuda_err_);
    check_cb(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N,
                          w.rows, T, w.cols, &alpha,
                          w.data, CUDA_R_16BF, w.cols,
                          d_gemm_act_bf16_, CUDA_R_16BF, w.cols,
                          &beta, y, CUDA_R_32F, w.rows,
                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
             "cublasGemmEx", cuda_err_);
}

void InklingSession::run_moe_layer(const LayerWeights& lw, const float* x_f32, float* out_f32, int T, bool is_prefill) {
    if (T <= 0) return;
    const Inkling2Meta& m = model_.meta();
    const int E = m.n_routed_experts;
    const int K = m.num_experts_per_tok;
    const int H = m.hidden_size;
    const int F = m.intermediate_size;
    const int pairs = T * K;
    cudaStream_t cu = static_cast<cudaStream_t>(stream_);

    // 1. Official Inkling-2 sigmoid router with bias + top-8 + unbiased normalized weights * route_scale (8.0).
    moengine::kernels::RouterArgs rargs;
    rargs.n_expert = E;
    rargs.n_embd = H;
    rargs.k = K;
    rargs.weight_scale = m.route_scale;
    rargs.gate = moengine::kernels::RouterGate::Sigmoid;

    if (T <= kMaxBatchRows) {
        moengine::kernels::router_bf16(x_f32, lw.router_gate.data, lw.router_bias, T, rargs,
                                       moe_->d_router_logits, moe_->d_ids, moe_->d_weights, stream_);
    } else {
        bf16_linear(x_f32, lw.router_gate, moe_->d_router_logits, T);
        moengine::kernels::router_select(moe_->d_router_logits, lw.router_bias, T, rargs,
                                         moe_->d_ids, moe_->d_weights, stream_);
    }

    core::ElasticExpertCache& cache = lw.is_mxfp8 ? model_.mxfp8_cache() : model_.nvfp4_cache();
    const uint8_t* host_arena = lw.is_mxfp8 ? model_.mxfp8_host_arena() : model_.nvfp4_host_arena();
    const uint64_t blob_bytes = lw.is_mxfp8 ? model_.mxfp8_blob_bytes() : model_.nvfp4_blob_bytes();
    const uint64_t layer_bytes = lw.is_mxfp8 ? model_.mxfp8_layer_bytes() : model_.nvfp4_layer_bytes();
    const bool all_res = cache.all_resident();

    const unsigned long long* d_layer_blobs =
        reinterpret_cast<const unsigned long long*>(cache.d_expert_table()) + static_cast<size_t>(lw.sub_idx) * E;

    // 2. Fast prefill path on Blackwell Tensor Cores (FP4 / MXFP8) when T > kMaxBatchRows and shape is supported.
    const bool fp4_tc_shape =
        (H == 2304 || H == 2048 || H == 2816 || H == 1536) && (F == 1152 || F == 1536 || F == 512);
    const bool mxfp8_tc_shape = ((H % 128) == 0) && ((F % 128) == 0);
    const bool can_tc_prefill = is_prefill && T > kMaxBatchRows && (lw.is_mxfp8 ? mxfp8_tc_shape : fp4_tc_shape);
    if (can_tc_prefill) {
        const unsigned long long* prefill_blobs = d_layer_blobs;
        if (!all_res) {
            // Stage only spilled experts for this layer into a compact transient device buffer.
            std::vector<int> miss_experts;
            miss_experts.reserve(static_cast<size_t>(E));
            std::vector<unsigned long long> h_tbl(static_cast<size_t>(E), 0ull);
            for (int e = 0; e < E; ++e) {
                const uint8_t* vptr = cache.peek_raw(lw.sub_idx, e);
                if (vptr) {
                    h_tbl[static_cast<size_t>(e)] = reinterpret_cast<unsigned long long>(vptr);
                } else {
                    miss_experts.push_back(e);
                }
            }
            if (!miss_experts.empty()) {
                const size_t need_stage = miss_experts.size() * blob_bytes;
                if (moe_->d_stage_bytes < need_stage) {
                    if (moe_->d_stage_blobs) cudaFree(moe_->d_stage_blobs);
                    moe_->d_stage_blobs = nullptr;
                    moe_->d_stage_bytes = 0;
                    if (cudaMalloc(&moe_->d_stage_blobs, need_stage) == cudaSuccess) {
                        moe_->d_stage_bytes = need_stage;
                    } else {
                        (void) cudaGetLastError();  // clear sticky OOM before borrowing/fallback
                        model_.lend_vram_for_kv(need_stage, /*allow_below_min=*/false);
                        // Re-snapshot expert VRAM pointers because lend_vram_for_kv may have evicted slots.
                        miss_experts.clear();
                        std::fill(h_tbl.begin(), h_tbl.end(), 0ull);
                        for (int e = 0; e < E; ++e) {
                            const uint8_t* vptr = cache.peek_raw(lw.sub_idx, e);
                            if (vptr) h_tbl[static_cast<size_t>(e)] = reinterpret_cast<unsigned long long>(vptr);
                            else miss_experts.push_back(e);
                        }
                        const size_t retry_stage = miss_experts.size() * blob_bytes;
                        if (retry_stage > 0 && cudaMalloc(&moe_->d_stage_blobs, retry_stage) == cudaSuccess) {
                            moe_->d_stage_bytes = retry_stage;
                        } else if (retry_stage > 0) {
                            (void) cudaGetLastError();
                        }
                    }
                }
                if (!moe_->d_stage_blobs) {
                    moengine::log::warn("moengine inkling2", "prefill stage arena failed: need %.0f MiB for %zu spilled experts; falling back to decode chunks",
                                        (double) need_stage / 1048576.0, miss_experts.size());
                    // Tight VRAM fallback: execute in small chunks via hybrid GPU+CPU path (zero extra VRAM).
                    for (int off = 0; off < T; off += kMaxBatchRows) {
                        const int tn = std::min(kMaxBatchRows, T - off);
                        run_moe_layer(lw, x_f32 + static_cast<size_t>(off) * H,
                                      out_f32 + static_cast<size_t>(off) * H, tn, /*is_prefill=*/false);
                    }
                    return;
                }
                for (size_t mi = 0; mi < miss_experts.size(); ++mi) {
                    const int e = miss_experts[mi];
                    uint8_t* dst = moe_->d_stage_blobs + mi * blob_bytes;
                    const uint8_t* src = host_arena + static_cast<uint64_t>(lw.sub_idx) * layer_bytes +
                                         static_cast<uint64_t>(e) * blob_bytes;
                    check_cu(cudaMemcpyAsync(dst, src, blob_bytes, cudaMemcpyHostToDevice, cu),
                             "prefill expert stage H2D", cuda_err_);
                    h_tbl[static_cast<size_t>(e)] = reinterpret_cast<unsigned long long>(dst);
                }
                check_cu(cudaMemcpyAsync(moe_->d_stage_table, h_tbl.data(),
                                         static_cast<size_t>(E) * sizeof(unsigned long long),
                                         cudaMemcpyHostToDevice, cu),
                         "prefill stage table H2D", cuda_err_);
                prefill_blobs = moe_->d_stage_table;
            }
        }

        moengine::kernels::moe_sort(moe_->d_ids, T, K, E, moe_->d_sort_scratch, moe_->d_bounds,
                                    moe_->d_sorted_tok, moe_->d_sorted_dst, moe_->d_sorted_exp, stream_);

        if (!lw.is_mxfp8) {
            namespace fp4 = moengine::prefill::fp4;
            fp4::plan_blocks(moe_->d_bounds, E, moe_->d_tile_off, moe_->d_blk_off, stream_);
            fp4::quantize_tokens(x_f32, T, H, H, moe_->d_fp4_a4x, moe_->d_fp4_gsx, stream_, /*two=*/true);

            const int64_t n_blocks = fp4::max_blocks(pairs, E);
            const size_t down_off = static_cast<size_t>(2 * F) * moengine::safetensors::nvfp4_row_bytes(H);
            const size_t tail_off = static_cast<size_t>(direct_nvfp4_tail_offset(m));

            fp4::Product p_gu;
            p_gu.blobs = prefill_blobs;
            p_gu.w_off = 0;
            p_gu.w_rows = 2 * F;
            p_gu.w_cols = H;
            p_gu.n = E;
            p_gu.a4 = moe_->d_fp4_a4x;
            p_gu.gs = moe_->d_fp4_gsx;
            p_gu.bounds = moe_->d_bounds;
            p_gu.blk_off = moe_->d_blk_off;
            p_gu.blocks = n_blocks;
            p_gu.ids = moe_->d_sorted_tok;
            p_gu.tokens = T;
            p_gu.dst_f16 = moe_->d_h_f16;
            p_gu.ld_dst = F;
            p_gu.swiglu = true;
            p_gu.tail_off = tail_off;
            p_gu.gate_softcap = m.mlp_gate_softcap;
            p_gu.up_softcap = m.mlp_up_softcap;
            p_gu.down_tail = true;
            p_gu.two = true;
            fp4::run(p_gu, stream_);

            fp4::quantize_f16(moe_->d_h_f16, moe_->d_bounds, moe_->d_tile_off, E,
                              moe_->d_fp4_a4h, moe_->d_fp4_gsh, F, F, pairs, stream_);

            fp4::Product p_dn;
            p_dn.blobs = prefill_blobs;
            p_dn.w_off = down_off;
            p_dn.w_rows = H;
            p_dn.w_cols = F;
            p_dn.n = E;
            p_dn.a4 = moe_->d_fp4_a4h;
            p_dn.gs = moe_->d_fp4_gsh;
            p_dn.bounds = moe_->d_bounds;
            p_dn.tile_off = moe_->d_tile_off;
            p_dn.blk_off = moe_->d_blk_off;
            p_dn.blocks = n_blocks;
            p_dn.dst = moe_->d_expert_y;
            p_dn.dst_ids = moe_->d_sorted_dst;
            p_dn.ld_dst = H;
            p_dn.tail_off = tail_off;
            p_dn.down_tail = true;
            p_dn.two = true;
            fp4::run(p_dn, stream_);
        } else {
            namespace mx8 = moengine::prefill::mxfp8;
            mx8::plan_blocks(moe_->d_bounds, E, moe_->d_blk_off, stream_);
            mx8::quantize_tokens(x_f32, T, H, H, moe_->d_mx8_act_x, stream_);

            const int64_t n_blocks = mx8::max_blocks(pairs, E);
            const size_t down_off = static_cast<size_t>(2 * F) * moengine::safetensors::mxfp8_row_bytes(H);

            mx8::Product p_gu;
            p_gu.blobs = prefill_blobs;
            p_gu.w_off = 0;
            p_gu.w_rows = 2 * F;
            p_gu.w_cols = H;
            p_gu.n = E;
            p_gu.act = moe_->d_mx8_act_x;
            p_gu.act_rows = T;
            p_gu.bounds = moe_->d_bounds;
            p_gu.blk_off = moe_->d_blk_off;
            p_gu.blocks = n_blocks;
            p_gu.ids = moe_->d_sorted_tok;
            p_gu.dst_f16 = moe_->d_h_f16;
            p_gu.ld_dst = F;
            p_gu.swiglu = true;
            p_gu.gate_softcap = m.mlp_gate_softcap;
            p_gu.up_softcap = m.mlp_up_softcap;
            mx8::run(p_gu, stream_);

            mx8::quantize_f16(moe_->d_h_f16, pairs, F, F, moe_->d_mx8_act_h, stream_);

            mx8::Product p_dn;
            p_dn.blobs = prefill_blobs;
            p_dn.w_off = down_off;
            p_dn.w_rows = H;
            p_dn.w_cols = F;
            p_dn.n = E;
            p_dn.act = moe_->d_mx8_act_h;
            p_dn.act_rows = pairs;
            p_dn.bounds = moe_->d_bounds;
            p_dn.blk_off = moe_->d_blk_off;
            p_dn.blocks = n_blocks;
            p_dn.dst = moe_->d_expert_y;
            p_dn.dst_ids = moe_->d_sorted_dst;
            p_dn.ld_dst = H;
            mx8::run(p_dn, stream_);
        }

        kernels::moe_combine_f32(moe_->d_expert_y, moe_->d_weights, T, K, H, out_f32, stream_);
        return;
    }

    if (T > kMaxBatchRows) {
        for (int off = 0; off < T; off += kMaxBatchRows) {
            const int tn = std::min(kMaxBatchRows, T - off);
            run_moe_layer(lw, x_f32 + static_cast<size_t>(off) * H,
                          out_f32 + static_cast<size_t>(off) * H, tn, /*is_prefill=*/false);
        }
        return;
    }

    // 3. Decode / small-batch path (T <= kMaxBatchRows): width-invariant native grouped GPU kernels + CPU fallback on misses.
    // Type 40 (NVFP4) consumes raw FP32 activations directly; L20-23 MXFP8 consumes dynamic MXFP8 activations natively.
    const bool use_doorbell = !all_res && doorbell_ != nullptr;
    if (use_doorbell) {
        // Graph-capturable path: publish the visit's ids/input rows to mapped host memory and ring the CPU coordinator
        // before the GPU hit kernel; a wait kernel then guarantees the CPU rows are ready before merge reads them.
        kernels::cpu_ring(moe_->d_ids, x_f32, T, static_cast<int>(lw.layer_idx), K, H, d_layer_blobs,
                          doorbell_->x_dev(), doorbell_->ids_dev(), doorbell_->miss_dev(),
                          doorbell_->bell_dev(), doorbell_->seq_dev(), stream_);
    } else if (!all_res) {
        check_cu(cudaMemcpyAsync(moe_->h_ids, moe_->d_ids, static_cast<size_t>(pairs) * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, cu),
                 "moe ids D2H", cuda_err_);
        check_cu(cudaMemcpyAsync(moe_->h_x, x_f32, static_cast<size_t>(T) * H * sizeof(float),
                                 cudaMemcpyDeviceToHost, cu),
                 "moe x D2H", cuda_err_);
        if (cudaEventRecord(static_cast<cudaEvent_t>(d2h_ev_), cu) != cudaSuccess)
            check_cu(cudaGetLastError(), "moe D2H event record", cuda_err_);
    }
    moengine::kernels::moe_plan(moe_->d_ids, T, K, E, d_layer_blobs, moe_->d_grp_ptr, moe_->d_grp_start,
                                moe_->d_n_groups, moe_->d_ent_dst, moe_->d_ent_tok, stream_);

    if (lw.is_mxfp8) {
        kernels::mxfp8_expert_grouped(moe_->d_grp_ptr, moe_->d_grp_start, moe_->d_n_groups,
                                      moe_->d_ent_dst, moe_->d_ent_tok, T, pairs, pairs,
                                      H, F, m.mlp_gate_softcap, m.mlp_up_softcap,
                                      x_f32, moe_->d_grouped_scratch, moe_->d_expert_y, stream_);
    } else {
        moengine::kernels::native_expert_grouped(model_.gpu_nvfp4_layout(), moe_->d_grp_ptr, moe_->d_grp_start,
                                                 moe_->d_n_groups, moe_->d_ent_dst, moe_->d_ent_tok, pairs, pairs,
                                                 static_cast<const void*>(x_f32), moe_->d_grouped_scratch,
                                                 moe_->d_expert_y, stream_);
    }

    if (use_doorbell) {
        kernels::cpu_wait(doorbell_->bell_dev(), stream_);
        check_cu(cudaMemcpyAsync(doorbell_->miss_copy_dev(), doorbell_->miss_host(), static_cast<size_t>(pairs),
                                 cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream_)),
                 "moe cpu miss mask H2D", cuda_err_);
        check_cu(cudaMemcpyAsync(doorbell_->out_copy_dev(), doorbell_->out_host(), static_cast<size_t>(pairs) * H * sizeof(float),
                                 cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream_)),
                 "moe cpu output H2D", cuda_err_);
        kernels::cpu_merge(doorbell_->miss_copy_dev(), doorbell_->out_copy_dev(), moe_->d_expert_y, pairs, H, stream_);
    } else if (!all_res) {
        // Hybrid CPU fallback for spilled experts, now truly overlapped with the GPU hit kernel.
        cudaEventSynchronize(static_cast<cudaEvent_t>(d2h_ev_));

        std::vector<int> miss_pairs;
        miss_pairs.reserve(static_cast<size_t>(pairs));
        for (int p = 0; p < pairs; ++p) {
            const int e = moe_->h_ids[p];
            if (e < 0 || e >= E) continue;
            if (cache.peek(lw.sub_idx, e, /*count_stats=*/true) == nullptr) {
                cache.note_miss(lw.sub_idx, e);
                miss_pairs.push_back(p);
            }
        }

        if (!miss_pairs.empty()) {
            const moengine::kernels::cpu::NativeFmt& fmt =
                lw.is_mxfp8 ? model_.cpu_mxfp8_fmt() : model_.cpu_nvfp4_fmt();
            const size_t act_stride = std::max<size_t>(fmt.act_bytes, 64u);
            moe_->cpu_act_buf.resize(static_cast<size_t>(T) * act_stride);
            for (int t = 0; t < T; ++t) {
                moengine::kernels::cpu::native_quant_act(
                    fmt, moe_->h_x + static_cast<size_t>(t) * H,
                    moe_->cpu_act_buf.data() + static_cast<size_t>(t) * act_stride);
            }

            // Compute missed pairs on CPU thread pool (host participates directly).
            const int n_miss = static_cast<int>(miss_pairs.size());
            moe_->cpu_ff_buf.resize(static_cast<size_t>(n_miss) * F);
            const size_t h_stride = std::max<size_t>(fmt.h_bytes, 64u);
            moe_->cpu_hq_buf.resize(static_cast<size_t>(n_miss) * h_stride);

            auto run_one = [&](int mi) {
                const int p = miss_pairs[static_cast<size_t>(mi)];
                const int t = p / K;
                const int e = moe_->h_ids[p];
                const uint8_t* blob = host_arena + static_cast<uint64_t>(lw.sub_idx) * layer_bytes +
                                      static_cast<uint64_t>(e) * blob_bytes;
                const void* act_ptrs[1] = {moe_->cpu_act_buf.data() + static_cast<size_t>(t) * act_stride};
                float* ff_ptrs[1] = {moe_->cpu_ff_buf.data() + static_cast<size_t>(mi) * F};
                moengine::kernels::cpu::native_gu_rows(fmt, blob, act_ptrs, 1, ff_ptrs, 0, F);

                uint8_t* hq = moe_->cpu_hq_buf.data() + static_cast<size_t>(mi) * h_stride;
                moengine::kernels::cpu::native_quant_h(fmt, ff_ptrs[0], hq);
                const void* hq_ptrs[1] = {hq};
                float* out_ptrs[1] = {moe_->h_cpu_y + static_cast<size_t>(p) * H};
                moengine::kernels::cpu::native_down_rows(fmt, blob, hq_ptrs, 1, out_ptrs, 0, H);
            };

            if (cpu_pool_ && n_miss > 1) {
                // Group miss pairs by expert id for SIMD multi-token parallel execution across physical cores.
                std::vector<moengine::kernels::cpu::ExpertJobMulti> jobs;
                jobs.reserve(static_cast<size_t>(n_miss));
                std::vector<int> exp_to_job(static_cast<size_t>(E), -1);
                for (int mi = 0; mi < n_miss; ++mi) {
                    const int p = miss_pairs[static_cast<size_t>(mi)];
                    const int t = p / K;
                    const int e = moe_->h_ids[p];
                    int jidx = exp_to_job[static_cast<size_t>(e)];
                    if (jidx < 0 || jobs[static_cast<size_t>(jidx)].nt >= moengine::kernels::cpu::MAXT) {
                        jidx = static_cast<int>(jobs.size());
                        exp_to_job[static_cast<size_t>(e)] = jidx;
                        moengine::kernels::cpu::ExpertJobMulti j{};
                        j.blob = host_arena + static_cast<uint64_t>(lw.sub_idx) * layer_bytes +
                                 static_cast<uint64_t>(e) * blob_bytes;
                        jobs.push_back(j);
                    }
                    auto& j = jobs[static_cast<size_t>(jidx)];
                    j.nact[j.nt] = moe_->cpu_act_buf.data() + static_cast<size_t>(t) * act_stride;
                    j.out[j.nt] = moe_->h_cpu_y + static_cast<size_t>(p) * H;
                    j.nt += 1;
                }
                cpu_pool_->run_split_multi_native(fmt, jobs.data(), static_cast<int>(jobs.size()));
            } else {
                for (int mi = 0; mi < n_miss; ++mi) run_one(mi);
            }

            // Upload computed miss pair rows into d_expert_y.
            for (int p : miss_pairs) {
                check_cu(cudaMemcpyAsync(moe_->d_expert_y + static_cast<size_t>(p) * H,
                                         moe_->h_cpu_y + static_cast<size_t>(p) * H,
                                         static_cast<size_t>(H) * sizeof(float),
                                         cudaMemcpyHostToDevice, cu),
                         "moe cpu miss H2D", cuda_err_);
            }
        }
    }

    kernels::moe_combine_f32(moe_->d_expert_y, moe_->d_weights, T, K, H, out_f32, stream_);
}


// ================================ CPU expert doorbell coordinator ================================

InklingCpuDoorbell::InklingCpuDoorbell(InklingModel& model, moengine::kernels::cpu::ExpertPool* pool,
                                       int H, int K, int E, int max_rows)
    : model_(model), pool_(pool), H_(H), K_(K), E_(E), max_rows_(max_rows) {
    const size_t pairs = static_cast<size_t>(max_rows_) * static_cast<size_t>(K_);
    bool ok =
        cudaHostAlloc(reinterpret_cast<void**>(&bell_h_), sizeof(kernels::CpuBell), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&bell_d_), bell_h_, 0) == cudaSuccess &&
        cudaHostAlloc(reinterpret_cast<void**>(&x_h_), pairs * static_cast<size_t>(H_) * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&x_d_), x_h_, 0) == cudaSuccess &&
        cudaHostAlloc(reinterpret_cast<void**>(&ids_h_), pairs * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&ids_d_), ids_h_, 0) == cudaSuccess &&
        cudaHostAlloc(reinterpret_cast<void**>(&miss_h_), pairs, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&miss_d_), miss_h_, 0) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&miss_copy_), pairs) == cudaSuccess &&
        cudaHostAlloc(reinterpret_cast<void**>(&out_h_), pairs * static_cast<size_t>(H_) * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&out_d_), out_h_, 0) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&out_copy_), pairs * static_cast<size_t>(H_) * sizeof(float)) == cudaSuccess &&
        cudaMalloc(reinterpret_cast<void**>(&seq_), 2 * sizeof(uint32_t)) == cudaSuccess &&
        cudaMemset(seq_, 0, 2 * sizeof(uint32_t)) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        moengine::log::error("moengine inkling2", "cannot allocate the CPU expert doorbell buffers");
        return;
    }
    *bell_h_ = kernels::CpuBell{};
    thread_ = std::thread([this] { run_loop(); });
}

InklingCpuDoorbell::~InklingCpuDoorbell() {
    stop();
    if (thread_.joinable()) thread_.join();
    if (seq_) cudaFree(seq_);
    if (out_copy_) cudaFree(out_copy_);
    if (miss_copy_) cudaFree(miss_copy_);
    for (void* q : {static_cast<void*>(bell_h_), static_cast<void*>(x_h_), static_cast<void*>(ids_h_),
                    static_cast<void*>(miss_h_), static_cast<void*>(out_h_)})
        if (q) cudaFreeHost(q);
}

void InklingCpuDoorbell::stop() {
    if (bell_h_) std::atomic_ref<uint32_t>(bell_h_->abort).store(1u, std::memory_order_release);
    stop_.store(true, std::memory_order_release);
}

void InklingCpuDoorbell::process(int layer, int rows, uint32_t ticket) {
    if (layer < 0 || layer >= static_cast<int>(model_.layers().size())) {
        std::atomic_ref<uint32_t>(bell_h_->done).store(ticket, std::memory_order_release);
        return;
    }
    int rows_any = 0;
    for (int p = 0; p < rows * K_; ++p) rows_any |= miss_h_[p];
    if (rows_any) {
        const LayerWeights& lw = model_.layers()[static_cast<size_t>(layer)];
        const moengine::kernels::cpu::NativeFmt& fmt =
            lw.is_mxfp8 ? model_.cpu_mxfp8_fmt() : model_.cpu_nvfp4_fmt();
        const uint8_t* host_arena = lw.is_mxfp8 ? model_.mxfp8_host_arena() : model_.nvfp4_host_arena();
        const uint64_t blob_bytes = lw.is_mxfp8 ? model_.mxfp8_blob_bytes() : model_.nvfp4_blob_bytes();
        const uint64_t layer_bytes = lw.is_mxfp8 ? model_.mxfp8_layer_bytes() : model_.nvfp4_layer_bytes();
        if (host_arena != nullptr && pool_ != nullptr) {
            thread_local std::vector<uint8_t> acts;
            thread_local std::vector<moengine::kernels::cpu::ExpertJobMulti> jobs;
            thread_local std::vector<int> expert_job;
            const size_t act_stride = std::max<size_t>(fmt.act_bytes, 64u);
            acts.resize(static_cast<size_t>(rows) * act_stride);
            for (int t = 0; t < rows; ++t)
                moengine::kernels::cpu::native_quant_act(
                    fmt, x_h_ + static_cast<size_t>(t) * H_,
                    acts.data() + static_cast<size_t>(t) * act_stride);
            expert_job.assign(static_cast<size_t>(E_), -1);
            jobs.clear();
            for (int p = 0; p < rows * K_; ++p) {
                if (!miss_h_[p]) continue;
                const int e = ids_h_[p];
                if (e < 0 || e >= E_) continue;
                const int t = p / K_;
                int j = expert_job[static_cast<size_t>(e)];
                if (j < 0 || jobs[static_cast<size_t>(j)].nt >= moengine::kernels::cpu::MAXT) {
                    j = static_cast<int>(jobs.size());
                    expert_job[static_cast<size_t>(e)] = j;
                    moengine::kernels::cpu::ExpertJobMulti job{};
                    job.blob = host_arena + static_cast<uint64_t>(lw.sub_idx) * layer_bytes +
                               static_cast<uint64_t>(e) * blob_bytes;
                    jobs.push_back(job);
                }
                auto& job = jobs[static_cast<size_t>(j)];
                job.nact[job.nt] = acts.data() + static_cast<size_t>(t) * act_stride;
                job.out[job.nt] = out_h_ + static_cast<size_t>(p) * H_;
                ++job.nt;
            }
            if (!jobs.empty())
                pool_->run_split_multi_native(fmt, jobs.data(), static_cast<int>(jobs.size()));
        }
    }
    std::atomic_thread_fence(std::memory_order_release);
    std::atomic_ref<uint32_t>(bell_h_->done).store(ticket, std::memory_order_release);

}

void InklingCpuDoorbell::run_loop() {
    uint32_t spins = 0;
    while (!stop_.load(std::memory_order_acquire)) {
        const uint32_t code = std::atomic_ref<uint32_t>(bell_h_->ring).load(std::memory_order_acquire);
        if (code == 0) {
            if ((++spins & 1023u) == 0) std::this_thread::yield();
            else moengine::platform::cpu_relax();
            continue;
        }
        spins = 0;
        std::atomic_ref<uint32_t>(bell_h_->ring).store(0u, std::memory_order_relaxed);
        const uint32_t ticket = bell_h_->ticket;
        const int rows = static_cast<int>((code >> 16) & 0xFFu);
        const int layer = static_cast<int>((code >> 8) & 0xFFu);
        process(layer, rows, ticket);
    }
}

void InklingSession::ensure_doorbell() {
    if (doorbell_ || model_.all_experts_resident()) return;
    if (!cpu_pool_) return;
    doorbell_ = std::make_unique<InklingCpuDoorbell>(
        model_, cpu_pool_.get(), model_.meta().hidden_size, model_.meta().num_experts_per_tok,
        model_.meta().n_routed_experts, kMaxBatchRows);
    moengine::log::info("moengine inkling2", "CPU expert doorbell ready (graph-capturable hybrid decode)");
}

}  // namespace moengine::models::inkling2
