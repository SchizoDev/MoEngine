// src/models/nemochonk/dflash2.cpp - NemoChonk adapter over shared moengine::spec::Dflash2Drafter.
#include "moengine/models/nemochonk/dflash2.hpp"

#include "moengine/kernels/bf16_gemv.hpp"
#include "moengine/kernels/logprobs.hpp"
#include "moengine/kernels/native_mmvq.hpp"
#include "models/nemochonk/kernels/nemochonk_kernels.hpp"
#include "models/nemochonk/model.hpp"

#include <algorithm>

namespace moengine::models::nemochonk {
namespace {

spec::Dflash2TargetGeom geom_of(int64_t n_embd, int64_t n_layers) { return {n_embd, n_layers}; }

}  // namespace

bool Dflash2Config::from_meta(const core::Json& meta, int64_t n_embd, int64_t n_layers, uint64_t section_bytes,
                              Dflash2Config& out, std::string& err) {
    return spec::Dflash2Config::from_meta(meta, geom_of(n_embd, n_layers), section_bytes, out, err,
                                          /*allow_last_target=*/true);
}

Dflash2Drafter::~Dflash2Drafter() {
    for (void* p : head_allocs_) cudaFree(p);
}

void* Dflash2Drafter::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        (void) cudaGetLastError();
        return nullptr;
    }
    head_allocs_.push_back(p);
    return p;
}

uint64_t Dflash2Drafter::plan_bytes(const Dflash2Config& c, int64_t n_embd, int64_t n_layers, int sessions,
                                    uint64_t section_bytes, int64_t n_vocab, spec::Dflash2WeightFormat wf) {
    uint64_t bytes = spec::Dflash2Drafter::plan_bytes(c, geom_of(n_embd, n_layers), sessions, section_bytes, wf);
    if (n_vocab > 0 && n_embd > 0 && c.block > 0) {
        bytes += static_cast<uint64_t>(c.block) * static_cast<uint64_t>(n_vocab) * sizeof(float);
        bytes += moengine::kernels::native_mxfp8_act_bytes(static_cast<int>(n_embd), c.block);
        bytes += static_cast<uint64_t>(
                     moengine::kernels::row_logprobs_scratch_floats(c.block, static_cast<int>(n_vocab))) *
                 sizeof(float);
        bytes += 64ull * sizeof(int32_t);
    }
    return bytes;
}

bool Dflash2Drafter::load(const core::FileRange& section, const core::Json& meta, int64_t n_embd, int64_t n_layers,
                          int sessions, spec::Dflash2WeightFormat wf, std::string& err) {
    n_embd_ = n_embd;
    return core_.load(section, meta, geom_of(n_embd, n_layers), sessions, wf, err, /*full_kv_cap=*/0,
                      /*allow_last_target=*/true);
}

bool Dflash2Drafter::bind(const DenseMatrix* head, const uint16_t* tok_embeddings, int64_t n_vocab, std::string& err) {
    if (head == nullptr || head->planes == nullptr || head->rows <= 0 || head->cols <= 0) {
        err = "dflash2: the target's output head is missing";
        return false;
    }
    if (head->cols != n_embd_ || head->rows != n_vocab) {
        err = "dflash2: the target head has shape [" + std::to_string(head->rows) + ", " +
              std::to_string(head->cols) + "], expected [" + std::to_string(n_vocab) + ", " +
              std::to_string(n_embd_) + "]";
        return false;
    }
    if (tok_embeddings == nullptr) {
        err = "dflash2: the target's embedding table is missing";
        return false;
    }
    head_ = head;
    n_vocab_ = n_vocab;

    bool ok = true;
    const int B = core_.config().block;
    hq_ = dev(moengine::kernels::native_mxfp8_act_bytes(static_cast<int>(n_embd_), B), ok);
    logits_ = static_cast<float*>(dev(static_cast<size_t>(B) * static_cast<size_t>(n_vocab) * sizeof(float), ok));
    lp_scr_ = static_cast<float*>(
        dev(static_cast<size_t>(
                moengine::kernels::row_logprobs_scratch_floats(B, static_cast<int>(n_vocab))) *
                sizeof(float),
            ok));
    const size_t n_picks = static_cast<size_t>(std::max(64, B));
    picks_ = static_cast<int32_t*>(dev(n_picks * sizeof(int32_t), ok));
    if (!ok) {
        err = "dflash2: out of device memory for target head buffers";
        return false;
    }
    cudaMemset(picks_, 0, n_picks * sizeof(int32_t));

    spec::Dflash2TargetHooks hooks;
    hooks.embed = [this, tok_embeddings](const int32_t* d_tok, int T, float* d_out, cudaStream_t s) {
        kernels::wide_residual_init_gather(tok_embeddings, d_tok, d_out, T, static_cast<int>(n_embd_),
                                           static_cast<int>(n_vocab_), 1, s);
    };
    hooks.score_topk = [this](const float* d_xn, int T, int top_k, float* d_lp, int lp_stride, cudaStream_t s) {
        (void) lp_stride;
        if (head_->bf16) {
            if (T == 1) {
                moengine::kernels::bf16_gemv_fp32_mmvf(d_xn, head_->bf16_weights(), logits_,
                                                       static_cast<int>(n_embd_), static_cast<int>(head_->rows), s);
            } else {
                moengine::kernels::bf16_gemv_fp32_mmvf_multi(
                    d_xn, static_cast<int>(n_embd_), head_->bf16_weights(), logits_, static_cast<int>(head_->rows),
                    static_cast<int>(n_embd_), static_cast<int>(head_->rows), T, s);
            }
        } else {
            moengine::kernels::native_quantize_mxfp8(d_xn, hq_, static_cast<int>(n_embd_), T, s);
            moengine::kernels::native_mxfp8_a8_mmvq(head_->planes, hq_, logits_, static_cast<int>(n_embd_),
                                                   static_cast<int>(head_->rows), T, s);
        }
        moengine::kernels::row_logprobs(logits_, T, static_cast<int>(head_->rows), picks_, top_k, d_lp, lp_scr_, s);
    };
    return core_.bind(std::move(hooks), n_vocab, err);
}

}  // namespace moengine::models::nemochonk
