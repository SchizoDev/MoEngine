// src/models/qwen4exp/decode/dflash2.cpp - thin Qwen4Exp adapter over shared moengine::spec::Dflash2Drafter.
#include "moengine/models/qwen4exp/decode/dflash2.hpp"

#include "moengine/core/on_device.hpp"
#include "moengine/core/weights.hpp"
#include "moengine/kernels/bf16_gemv.hpp"
#include "moengine/kernels/iq_kernels.hpp"
#include "moengine/kernels/logprobs.hpp"
#include "moengine/kernels/native_mmvq.hpp"
#include "moengine/kernels/q80_screen.hpp"
#include "moengine/models/qwen4exp/decode/native_head.hpp"

#include <algorithm>

namespace moengine::core {
namespace {

constexpr int kGgmlQ8_0 = 8;

spec::Dflash2TargetGeom geom_of(const ModelGeometry& g) { return {g.n_embd, g.n_layers}; }

}  // namespace

bool Dflash2Config::from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& out,
                              std::string& err) {
    return spec::Dflash2Config::from_meta(meta, geom_of(g), section_bytes, out, err, /*allow_last_target=*/false);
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

uint64_t Dflash2Drafter::plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                                    uint64_t head_bytes, Dflash2Weights wf) {
    uint64_t bytes = spec::Dflash2Drafter::plan_bytes(c, geom_of(g), sessions, section_bytes, to_spec_weight_format(wf));
    if (kernels::q80_screen_supported((int) g.n_embd)) {
        const int64_t rows = (int64_t) (head_bytes / ((uint64_t) g.n_embd / 32 * 34));
        bytes += kernels::q80_screen_bytes((int) g.n_embd, rows) +
                 kernels::q80_screen_topk_scratch_bytes(rows, c.block);
    }
    return bytes;
}

bool Dflash2Drafter::load(const FileRange& section, const Json& meta, const ModelGeometry& g, int sessions,
                          Dflash2Weights wf, std::string& err) {
    n_embd_ = g.n_embd;
    return core_.load(section, meta, geom_of(g), sessions, to_spec_weight_format(wf), err, /*full_kv_cap=*/0,
                      /*allow_last_target=*/false);
}

bool Dflash2Drafter::bind(const NativeHead* head, int64_t n_vocab, std::string& err, const WeightTable* wt) {
    const bool has_native_head = head != nullptr && head->loaded() && !head->planes() &&
                                 kernels::native_mmvq_supported(head->type());
    const WeightRef* wo = (!has_native_head && wt != nullptr) ? wt->find("output.weight") : nullptr;
    const bool has_bf16_head = wo != nullptr && wo->kind == WeightKind::Bf16InF32 && wo->data != nullptr &&
                               wo->ne0 == n_embd_ && wo->ne1 == n_vocab;
    if (!has_native_head && !has_bf16_head) {
        err = "dflash2: the target's head is not in a form the drafter reads";
        return false;
    }
    const bool has_native_embed = native_embed() != nullptr;
    const WeightRef* we = (!has_native_embed && wt != nullptr) ? wt->find("token_embd.weight") : nullptr;
    const bool has_bf16_embed = we != nullptr && we->kind == WeightKind::Bf16InF32 && we->data != nullptr &&
                                we->ne0 == n_embd_ && we->ne0 % 256 == 0;
    if (!has_native_embed && !has_bf16_embed) {
        err = "dflash2: the target's embedding is neither the native table nor resident BF16";
        return false;
    }
    head_ = has_native_head ? head : nullptr;
    head_bf16_ = has_bf16_head ? wo : nullptr;
    embed_bf16_ = has_bf16_embed ? we : nullptr;
    n_vocab_ = n_vocab;

    bool ok = true;
    const int B = core_.config().block;
    if (has_native_head) {
        hq_ = dev((size_t) B * (size_t) n_embd_ * 2 + 4096, ok);
    }
    picks_ = (int32_t*) dev(64 * 4, ok);
    if (ok) cudaMemset(picks_, 0, 64 * 4);
    if (!ok) { err = "dflash2: out of device memory for target head buffers"; return false; }

    if (has_native_head && head->type() == kGgmlQ8_0 && kernels::q80_screen_supported((int) n_embd_)) {
        screen_ = dev(kernels::q80_screen_bytes((int) n_embd_, n_vocab), ok);
        screen_scr_ = dev(kernels::q80_screen_topk_scratch_bytes(n_vocab, B), ok);
        if (!ok) { err = "dflash2: out of device memory for the head's 2-bit copy"; return false; }
        kernels::q80_screen_pack(head->weights(), (int) n_embd_, n_vocab, screen_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {  // sync-ok: one-time drafter bind screen pack
            err = "dflash2: the head's 2-bit copy failed";
            return false;
        }
    } else {
        logits_ = (float*) dev((size_t) B * (size_t) n_vocab * 4, ok);
        lp_scr_ = (float*) dev(kernels::row_logprobs_scratch_floats(B, (int) n_vocab) * 4, ok);
        if (!ok) { err = "dflash2: out of device memory for the head's rows"; return false; }
    }

    spec::Dflash2TargetHooks hooks;
    hooks.embed = [this](const int32_t* d_tok, int T, float* d_out, cudaStream_t s) {
        if (native_embed() != nullptr) {
            native_embed()->gather_dev(d_tok, T, d_out, s);
        } else {
            kernels::iq_embed_rows(30, embed_bf16_->data, (size_t) embed_bf16_->ne0 * 2, d_tok, T, embed_bf16_->ne0,
                                   d_out, s);
        }
    };
    hooks.score_topk = [this](const float* d_xn, int T, int top_k, float* d_lp, int lp_stride, cudaStream_t s) {
        if (head_bf16_ != nullptr) {
            kernels::bf16_gemv_fp32_mmvf_cols(d_xn, (const uint16_t*) head_bf16_->data, logits_, (int) n_embd_,
                                              (int) n_vocab_, T, s);
            kernels::row_logprobs(logits_, T, (int) n_vocab_, picks_, top_k, d_lp, lp_scr_, s);
        } else {
            kernels::native_quantize_q8_1(d_xn, hq_, (int) n_embd_, T, s);
            if (screen_ != nullptr) {
                kernels::q80_screen_topk(screen_, head_->weights(), hq_, (int) n_embd_, n_vocab_, T, top_k,
                                         screen_scr_, d_lp, lp_stride, s);
            } else {
                kernels::native_mmvq(head_->type(), head_->weights(), hq_, logits_, (int) n_embd_, (int) n_vocab_, T,
                                     s);
                kernels::row_logprobs(logits_, T, (int) n_vocab_, picks_, top_k, d_lp, lp_scr_, s);
            }
        }
    };
    return core_.bind(std::move(hooks), n_vocab, err);
}

}  // namespace moengine::core
