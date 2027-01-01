// src/models/nemochonk/session_dense_moe.cpp - NemochonkSession dense linear dispatch and staged/MMQ MoE helpers.
#include "models/nemochonk/session_internal.hpp"

namespace moengine::models::nemochonk {

void NemochonkSession::plan_dense_rows(int rows) {
    if (rows == dense_plan_rows_ && d_dense_bounds_ != nullptr && d_dense_blk_ != nullptr) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(d_dense_bounds_, b, 8, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream_));
    p8::plan_blocks(d_dense_bounds_, 1, d_dense_blk_, stream_);
    dense_plan_rows_ = rows;
}

bool NemochonkSession::ensure_packed_act(const float* x, const DenseMatrix& w, int T, bool always) {
    const bool prefill = T > kMaxBatchRows;
    const PackFmt want = prefill ? PackFmt::Prefill : PackFmt::Decode;
    if (!always && packed_fmt_ == want && packed_cols_ == w.cols && packed_T_ == T) return true;
    if (prefill) {
        if (d_prefill_act_ == nullptr) {
            std::string err;
            if (!ensure_prefill_staging(err)) {
                moengine::log::error("moengine nemochonk", "MXFP8 prefill staging unavailable: %s", err.c_str());
                packed_fmt_ = PackFmt::None;
                packed_cols_ = 0;
                packed_T_ = 0;
                return false;
            }
        }
        p8::quantize_tokens(x, T, w.cols, w.cols, d_prefill_act_, stream_);
    } else {
        moengine::kernels::native_quantize_mxfp8(x, d_wgemm_act_, w.cols, T, stream_);
    }
    packed_fmt_ = want;
    packed_cols_ = w.cols;
    packed_T_ = T;
    return true;
}

bool NemochonkSession::dense_linear_emit_packed(const DenseMatrix& w, float* y, int ld_y, int T) {
    if (T > kMaxBatchRows) {
        if (d_prefill_act_ == nullptr || d_dense_bounds_ == nullptr || d_dense_blk_ == nullptr) {
            moengine::log::error("moengine nemochonk", "MXFP8 prefill buffers unavailable for dense linear");
            return false;
        }
        plan_dense_rows(T);
        p8::Product p;
        p.base = w.planes;
        p.w_rows = w.rows;
        p.w_cols = w.cols;
        p.n = 1;
        p.act = d_prefill_act_;
        p.act_rows = T;
        p.bounds = d_dense_bounds_;
        p.blk_off = d_dense_blk_;
        p.blocks = p8::max_blocks(T, 1);
        p.dst = y;
        p.ld_dst = ld_y;
        p8::run(p, stream_);
        return true;
    }
    // A decode/MTP call's output is contiguous columns with stride w.rows; callers with a strided layout combine
    // their matrices first (dense_linear3's GDP QKV path).
    moengine::kernels::native_mxfp8_a8_mmvq(w.planes, d_wgemm_act_, y, w.cols, w.rows, T, stream_);
    return true;
}

void NemochonkSession::bf16_dense_linear(const float* x, const DenseMatrix& w, float* y, int ld_y, int T) {
    // fork_moe's side stream and the main stream can call this concurrently (MoE gate/down vs DSA idx_wk): use
    // that stream's own cuBLAS handle/workspace and activation buffer.
    // Note: fork_moe swaps stream_ and side_stream_, so stream_ == side_stream_ would always be false!
    const bool on_side = on_side_stream_;
    void* const ch = on_side ? cublas_side_ : cublas_;
    void* const ws = on_side ? d_cublas_ws_side_ : d_cublas_ws_;
    uint16_t* const act = on_side ? d_bf16_act_side_ : d_bf16_act_;
    // Keep decode, speculative-verify, and continuous-batch widths (T <= kMaxBatchRows) on the bitwise
    // width-invariant `bf16_gemv_split_batch` path (1x weight bandwidth, identical 32-lane FP32 reduction tree
    // to T=1) so speculative verify windows never diverge from T=1 at MoE router boundaries.
    if (T > kMaxBatchRows && ch != nullptr && act != nullptr && T <= kSubChunk) {
        moengine::kernels::f32_to_bf16_bulk(x, act, static_cast<int64_t>(T) * w.cols, stream_);
        cublasHandle_t h = static_cast<cublasHandle_t>(ch);
        const cublasStatus_t ss = cublasSetStream(h, static_cast<cudaStream_t>(stream_));
        const cublasStatus_t ws_st = ws ? cublasSetWorkspace(h, ws, 8ull << 20) : CUBLAS_STATUS_SUCCESS;
        if (ss == CUBLAS_STATUS_SUCCESS && ws_st == CUBLAS_STATUS_SUCCESS) {
            const float one = 1.0f, zero = 0.0f;
            if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, T, w.cols, &one, w.bf16_weights(), CUDA_R_16BF,
                             w.cols, act, CUDA_R_16BF, w.cols, &zero, y, CUDA_R_32F, ld_y, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS) {
                return;
            }
            (void) cudaGetLastError();
        }
    }
    // Upstream BF16 dense layers use BF16 activations (f32 -> bf16 round before BF16xBF16->FP32 dot).
    if (act != nullptr && T <= kSubChunk) {
        moengine::kernels::f32_to_bf16_bulk(x, act, static_cast<int64_t>(T) * w.cols, stream_);
        moengine::kernels::bf16_gemv_split_batch(act, w.bf16_weights(), y, w.cols, w.rows, ld_y, T, stream_);
        return;
    }
    moengine::kernels::bf16_gemv_fp32_mmvf_multi(x, w.cols, w.bf16_weights(), y, ld_y, w.cols, w.rows, T, stream_);
}

void NemochonkSession::dense_linear_to(const float* x, const DenseMatrix& w, float* y, int ld_y, int T) {
    if (const auto* xf = model_.xform(); xf != nullptr && xf->has_linear_override() && T > kMaxBatchRows) [[unlikely]] {
        const uint32_t wfmt = w.bf16 ? static_cast<uint32_t>(ENGINE_FMT_BF16) : static_cast<uint32_t>(ENGINE_FMT_MXFP8);
        if (xf->supports_linear("nemochonk", "dense_linear", wfmt, w.rows, w.cols)) {
            LinearOverrideDesc desc{};
            desc.arch = "nemochonk";
            desc.op_role = "dense_linear";
            desc.layer = -1;
            desc.x = ActView{const_cast<float*>(x), static_cast<uint32_t>(ACT_F32), static_cast<int32_t>(w.cols)};
            desc.n_tokens = T;
            desc.pdl_flags = 0;
            desc.n_mats = 1;
            desc.mats[0] = LinearMatOutDesc{w.bf16 ? static_cast<const void*>(w.bf16_weights())
                                                   : static_cast<const void*>(w.planes),
                                            wfmt, static_cast<int32_t>(w.rows), static_cast<int32_t>(w.cols), y, ld_y};
            const auto slot = on_side_stream_ ? plugins::StreamSlot::Side : plugins::StreamSlot::Main;
            if (xf->linear_override(desc, slot, static_cast<cudaStream_t>(stream_)) == 0) return;
        }
    }
    if (w.bf16) {
        bf16_dense_linear(x, w, y, ld_y, T);
        return;
    }
    if (!ensure_packed_act(x, w, T, true) || !dense_linear_emit_packed(w, y, ld_y, T)) {
        if (ld_y == w.rows) {
            cudaMemsetAsync(y, 0, static_cast<size_t>(T) * static_cast<size_t>(w.rows) * sizeof(float),
                            static_cast<cudaStream_t>(stream_));
        }
    }
}

void NemochonkSession::dense_linear(const float* x, const DenseMatrix& w, float* y, int T) {
    dense_linear_to(x, w, y, w.rows, T);
}

void NemochonkSession::dense_linear_packed(const float* x, const DenseMatrix& w, float* y, int T) {
    if (w.bf16) {
        bf16_dense_linear(x, w, y, w.rows, T);
        return;
    }
    if (!ensure_packed_act(x, w, T, false) || !dense_linear_emit_packed(w, y, w.rows, T)) {
        cudaMemsetAsync(y, 0, static_cast<size_t>(T) * static_cast<size_t>(w.rows) * sizeof(float),
                        static_cast<cudaStream_t>(stream_));
    }
}

void NemochonkSession::dense_linear2(const float* x, const DenseMatrix& w0, float* y0, int ld0, const DenseMatrix& w1,
                                     float* y1, int ld1, int T) {
    if (w0.bf16 || w1.bf16) {
        dense_linear_to(x, w0, y0, ld0, T);
        dense_linear_to(x, w1, y1, ld1, T);
        return;
    }
    if (!ensure_packed_act(x, w0, T, true)) {
        if (ld0 == w0.rows) {
            cudaMemsetAsync(y0, 0, static_cast<size_t>(T) * static_cast<size_t>(w0.rows) * sizeof(float),
                            static_cast<cudaStream_t>(stream_));
        }
        if (ld1 == w1.rows) {
            cudaMemsetAsync(y1, 0, static_cast<size_t>(T) * static_cast<size_t>(w1.rows) * sizeof(float),
                            static_cast<cudaStream_t>(stream_));
        }
        return;
    }
    if (T <= kMaxBatchRows && w0.cols == w1.cols) {
        moengine::kernels::Mxfp8A8MultiDesc md{};
        md.n = 2;
        md.weights[0] = w0.planes;
        md.weights[1] = w1.planes;
        md.y[0] = y0;
        md.y[1] = y1;
        md.n_out[0] = w0.rows;
        md.n_out[1] = w1.rows;
        md.ld_y[0] = ld0;
        md.ld_y[1] = ld1;
        moengine::kernels::native_mxfp8_a8_mmvq_multi(md, d_wgemm_act_, w0.cols, T, stream_);
        return;
    }
    if (!dense_linear_emit_packed(w0, y0, ld0, T) && ld0 == w0.rows) {
        cudaMemsetAsync(y0, 0, static_cast<size_t>(T) * static_cast<size_t>(w0.rows) * sizeof(float),
                        static_cast<cudaStream_t>(stream_));
    }
    if (!dense_linear_emit_packed(w1, y1, ld1, T) && ld1 == w1.rows) {
        cudaMemsetAsync(y1, 0, static_cast<size_t>(T) * static_cast<size_t>(w1.rows) * sizeof(float),
                        static_cast<cudaStream_t>(stream_));
    }
}

void NemochonkSession::dense_linear3(const float* x, const DenseMatrix& w0, float* y0, int ld0, const DenseMatrix& w1,
                                     float* y1, int ld1, const DenseMatrix& w2, float* y2, int ld2, int T) {
    if (w0.bf16 || w1.bf16 || w2.bf16) {
        dense_linear_to(x, w0, y0, ld0, T);
        dense_linear_to(x, w1, y1, ld1, T);
        dense_linear_to(x, w2, y2, ld2, T);
        return;
    }
    if (!ensure_packed_act(x, w0, T, true)) {
        if (ld0 == w0.rows) {
            cudaMemsetAsync(y0, 0, static_cast<size_t>(T) * static_cast<size_t>(w0.rows) * sizeof(float),
                            static_cast<cudaStream_t>(stream_));
        }
        if (ld1 == w1.rows) {
            cudaMemsetAsync(y1, 0, static_cast<size_t>(T) * static_cast<size_t>(w1.rows) * sizeof(float),
                            static_cast<cudaStream_t>(stream_));
        }
        if (ld2 == w2.rows) {
            cudaMemsetAsync(y2, 0, static_cast<size_t>(T) * static_cast<size_t>(w2.rows) * sizeof(float),
                            static_cast<cudaStream_t>(stream_));
        }
        return;
    }
    if (T > kMaxBatchRows) {
        if (!dense_linear_emit_packed(w0, y0, ld0, T) && ld0 == w0.rows) {
            cudaMemsetAsync(y0, 0, static_cast<size_t>(T) * static_cast<size_t>(w0.rows) * sizeof(float),
                            static_cast<cudaStream_t>(stream_));
        }
        if (!dense_linear_emit_packed(w1, y1, ld1, T) && ld1 == w1.rows) {
            cudaMemsetAsync(y1, 0, static_cast<size_t>(T) * static_cast<size_t>(w1.rows) * sizeof(float),
                            static_cast<cudaStream_t>(stream_));
        }
        if (!dense_linear_emit_packed(w2, y2, ld2, T) && ld2 == w2.rows) {
            cudaMemsetAsync(y2, 0, static_cast<size_t>(T) * static_cast<size_t>(w2.rows) * sizeof(float),
                            static_cast<cudaStream_t>(stream_));
        }
        return;
    }
    if (w0.cols == w1.cols && w1.cols == w2.cols) {
        // GDP QKV writes its three projections into token-major slices of one [T][gdp_ch] buffer. If the three
        // weights are contiguous MXFP8 blocks (wq|wk|wv), multiply them as one matrix; otherwise fuse all three
        // into one multi-output MMVQ launch (DSA Q/K/V, MTP K/V/idx_K) sharing `d_wgemm_act_`.
        const uint64_t b0 = static_cast<uint64_t>(w0.rows) * static_cast<uint64_t>(w0.cols / 128) * 132ull;
        const uint64_t b1 = static_cast<uint64_t>(w1.rows) * static_cast<uint64_t>(w1.cols / 128) * 132ull;
        const int total_rows = w0.rows + w1.rows + w2.rows;
        if (w1.planes == w0.planes + b0 && w2.planes == w1.planes + b1 && y1 == y0 + w0.rows && y2 == y1 + w1.rows &&
            ld0 == total_rows && ld1 == total_rows && ld2 == total_rows) {
            moengine::kernels::native_mxfp8_a8_mmvq(w0.planes, d_wgemm_act_, y0, w0.cols, total_rows, T, stream_);
            return;
        }
        moengine::kernels::Mxfp8A8MultiDesc md{};
        md.n = 3;
        md.weights[0] = w0.planes;
        md.weights[1] = w1.planes;
        md.weights[2] = w2.planes;
        md.y[0] = y0;
        md.y[1] = y1;
        md.y[2] = y2;
        md.n_out[0] = w0.rows;
        md.n_out[1] = w1.rows;
        md.n_out[2] = w2.rows;
        md.ld_y[0] = ld0;
        md.ld_y[1] = ld1;
        md.ld_y[2] = ld2;
        moengine::kernels::native_mxfp8_a8_mmvq_multi(md, d_wgemm_act_, w0.cols, T, stream_);
        return;
    }
    dense_linear_emit_packed(w0, y0, ld0, T);
    dense_linear_emit_packed(w1, y1, ld1, T);
    dense_linear_emit_packed(w2, y2, ld2, T);
}

bool NemochonkSession::run_moe_mx8_batch(const void* const* d_w1_ptrs, const void* const* d_w2_ptrs,
                                         const int32_t* d_bounds, const int32_t* d_tokens, const int32_t* d_slots,
                                         int ng, int np, int max_rows, void* stream, std::string& err) {
    (void) max_rows;
    if (ng <= 0 || np <= 0) return true;
    const auto& m = model_.meta();
    const int latent_dim = m.expert_latent_dim;
    const int ff_dim = m.expert_hidden_dim;

    if (moengine::prefill::mxfp8::built() && (ff_dim % 128 == 0) && (latent_dim % 128 == 0) && d_mxfp8_blk_ != nullptr) {
        namespace mx8 = moengine::prefill::mxfp8;
        mx8::plan_blocks(d_bounds, ng, d_mxfp8_blk_, stream);
        mx8::quantize_rows(d_latent_in_, d_tokens, np, latent_dim, latent_dim, d_mx8_grp_xq_, stream);

        mx8::Product w1;
        w1.blobs = reinterpret_cast<const unsigned long long*>(d_w1_ptrs);
        w1.w_rows = ff_dim;
        w1.w_cols = latent_dim;
        w1.n = ng;
        w1.act = d_mx8_grp_xq_;
        w1.act_rows = np;
        w1.bounds = d_bounds;
        w1.blk_off = d_mxfp8_blk_;
        w1.blocks = mx8::max_blocks(np, ng);
        w1.dst = d_mx8_grp_h_;
        w1.ld_dst = ff_dim;
        w1.w_mxfp4 = true;
        // Fused squared-ReLU epilogue writes MXFP8 H planes directly from the W1 accumulator.
        w1.relu2_act = d_mx8_grp_hq_;
        w1.relu2_rows = np;
        w1.relu2_cap = m.squared_relu_clamp;
        mx8::run(w1, stream);

        mx8::Product w2 = w1;
        w2.blobs = reinterpret_cast<const unsigned long long*>(d_w2_ptrs);
        w2.w_rows = latent_dim;
        w2.w_cols = ff_dim;
        w2.w_mxfp4_colmajor = true;
        w2.act = d_mx8_grp_hq_;
        w2.act_rows = np;
        w2.relu2_act = nullptr;
        w2.relu2_rows = 0;
        w2.relu2_cap = 0.0f;
        w2.dst = d_mx8_grp_out_;
        w2.ld_dst = latent_dim;
        mx8::run(w2, stream);

        kernels::scatter_rows_to_slots(d_mx8_grp_out_, d_slots, d_prefill_slots_, np, latent_dim, stream);
        return true;
    }

    err = "nemochonk: MXFP8 prefill expert path unavailable (built=" +
          std::to_string(static_cast<int>(moengine::prefill::mxfp8::built())) +
          ", ff_dim=" + std::to_string(ff_dim) + ", latent_dim=" + std::to_string(latent_dim) +
          ", blk=" + std::to_string(d_mxfp8_blk_ != nullptr ? 1 : 0) + "): refusing silent Q8_1 MMQ fallback"; // qquant-ok: error message refusing legacy fallback
    moengine::log::error("moengine nemochonk", "%s", err.c_str());
    return false;
}


}  // namespace moengine::models::nemochonk
