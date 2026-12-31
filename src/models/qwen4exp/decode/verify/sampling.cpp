#include "moengine/core/device_copy.hpp"
#include "common.hpp"
#include "expert_plan.hpp"
#include "moengine/models/qwen4exp/decode/verify.hpp"
#include "moengine/models/qwen4exp/decode/native_head.hpp"
#include "moengine/core/on_device.hpp"
#include "moengine/platform/compiler.hpp"
#include "moengine/core/peer_experts.hpp"
#include "moengine/kernels/pdl.hpp"
#include "moengine/kernels/native_mmvq.hpp"
#include "moengine/kernels/logprobs.hpp"
#include "moengine/kernels/sampler.hpp"
#include <exception>
#include <string>
#include <vector>

namespace moengine::core {
using namespace verify_detail;

bool Verifier::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_logit_bias(bias, err)) return false;
    if (next_) return true;   // an earlier stage: the head, and so the sampling, is on the last one
    const OnDevice on_device(device_);
    if (!bias.empty() && bias.size() != (size_t) n_vocab_) {
        err = "logit_bias: the vocabulary size does not match";
        return false;
    }
    if (bias != logit_bias_host_ && !bias.empty()) {
        const size_t bytes = bias.size() * sizeof(float);
        if (!logit_bias_device_ && cudaMalloc((void**) &logit_bias_device_, bytes) != cudaSuccess) {
            err = "logit_bias: the upload failed";
            return false;
        }
        logit_bias_host_ = bias;
        // on cs_, the stream the draws run on: a plain cudaMemcpy does not order against it
        if (cudaMemcpyAsync(logit_bias_device_, logit_bias_host_.data(), bytes, cudaMemcpyHostToDevice, cs_) !=
                cudaSuccess ||
            cudaStreamSynchronize(cs_) != cudaSuccess) {
            logit_bias_host_.clear();
            err = "logit_bias: the upload failed";
            return false;
        }
    } else {
        logit_bias_host_ = bias;
    }
    sampling_.logit_bias = bias.empty() ? nullptr : logit_bias_device_;
    return true;
}

int Verifier::head_keep() const {
    using namespace moengine::kernels;
    if (!head_sampling_) return 1;   // the recorded greedy pick only
    if (sampling_.logit_bias != nullptr) return 0;
    if (hist_d_ != nullptr && sampling_.penalty_last_n > 0 &&
        (sampling_.penalty_repeat != 1.0f || sampling_.penalty_freq != 0.0f || sampling_.penalty_present != 0.0f))
        return 0;
    if (sampling_.greedy || sampling_.temperature <= 0.0f) return 1;
    return 0;
}

void Verifier::set_head_keep(int keep) {
    (void) keep;
    head_screened_ = false;
}

// on cs_, behind the window: whatever follows on the stream reads exact logits
bool Verifier::head_exact_again() const {
    return true;
}

bool Verifier::exact_head_rows(int T, std::string& err) {
    (void) T; (void) err;
    return true;
}

bool Verifier::reserve_wide_sampler(std::string& err) {
    if (next_ != nullptr) return next_->reserve_wide_sampler(err);   // a layer split: the head is on the last stage
    const OnDevice on_device(device_);
    if (moengine::kernels::sampler_wide_reserve((int) n_vocab_, cs_)) return true;
    err = "the sampler has no VRAM for a list longer than 64 entries (top_k 0 or above 64): about " +
          std::to_string((16 * (int64_t) n_vocab_ >> 20) + 1) + " MiB plus the sort's own";
    return false;
}

bool Verifier::resample_row(int t, int64_t pos0, const std::vector<float>& bias, int32_t& token, std::string& err) {
    if (next_ != nullptr) return next_->resample_row(t, pos0, bias, token, err);   // a layer split: the head is on the last stage
    const OnDevice on_device(device_);
    if (head_logits_ == nullptr || t < 0 || bias.size() != (size_t) n_vocab_) { err = "resample_row: no such row or a bad bias"; return false; }
    if (!head_exact_again()) { err = "resample_row: the exact head failed"; return false; }   // the mask reads every row
    const size_t bytes = bias.size() * sizeof(float);
    // on cs_ itself: the stream does not order against a plain cudaMemcpy, so the draw could read the previous bias
    if ((!row_bias_device_ && cudaMalloc((void**) &row_bias_device_, bytes) != cudaSuccess) ||
        cudaMemcpyAsync(row_bias_device_, bias.data(), bytes, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
        err = "resample_row: the bias upload failed";
        return false;
    }
    // a batch window's row draws with its own slot's sampling and position, as the window drew it
    moengine::kernels::SamplerParams sp;
    const int32_t* hist = nullptr;
    int hist_n = 0;
    if (last_batch_ && t < last_t_) {
        sp = slot_sp_[(size_t) last_rows_[t]];
        sp.counter = (uint64_t) last_pos_b_[t];
        if (bh_d_ != nullptr && sp.penalty_last_n > 0) { hist = bh_d_ + (size_t) t * (size_t) bh_len_; hist_n = bh_len_; }
        else sp.penalty_last_n = 0;
    } else {
        sp = sampling_;
        sp.counter = (uint64_t) pos0 + (uint64_t) t;
        if (hist_d_ != nullptr) { hist = hist_d_ + (size_t) t * (size_t) hist_len_; hist_n = (int) hist_len_; }
    }
    sp.logit_bias = row_bias_device_;
    moengine::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_, hist, hist_n, sp,
                  m_out_, cs_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "resample_row: the sampling failed"; return false; }
    token = ((volatile int32_t*) h_out_)[0];
    return true;
}

bool Verifier::row_logprobs(int t0, int n, const int32_t* picks, int top, float* host) {
    using moengine::kernels::kLogprobStride;
    if (next_ != nullptr) return next_->row_logprobs(t0, n, picks, top, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || picks == nullptr || t0 < 0 || n <= 0 || n_vocab_ <= 0) return false;
    const OnDevice on_device(device_);
    if (head_screened_ && !head_exact_again()) return false;
    if (lp_cap_ < (size_t) n) {
        if (lp_buf_ != nullptr) cudaFree(lp_buf_);
        lp_buf_ = nullptr;
        lp_cap_ = 0;
        const size_t floats = moengine::kernels::row_logprobs_scratch_floats(n, (int) n_vocab_) + (size_t) n * (kLogprobStride + 1);
        if (cudaMalloc((void**) &lp_buf_, floats * sizeof(float)) != cudaSuccess) return false;
        lp_cap_ = (size_t) n;
    }
    float* d_out = lp_buf_ + moengine::kernels::row_logprobs_scratch_floats((int) lp_cap_, (int) n_vocab_);
    int32_t* d_picks = reinterpret_cast<int32_t*>(d_out + lp_cap_ * kLogprobStride);
    if (cudaMemcpyAsync(d_picks, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess) return false;
    moengine::kernels::row_logprobs(head_logits_ + (size_t) t0 * (size_t) n_vocab_, n, (int) n_vocab_, d_picks, top, d_out,
                                  lp_buf_, cs_);
    return cudaMemcpyAsync(host, d_out, (size_t) n * kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, cs_) ==
               cudaSuccess && cudaStreamSynchronize(cs_) == cudaSuccess;
}

bool Verifier::copy_logits(int t, float* host) const {
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || t < 0 || n_vocab_ <= 0) return false;
    const OnDevice on_device(device_);
    if (head_screened_ && (!head_exact_again() || cudaStreamSynchronize(cs_) != cudaSuccess)) return false;
    return moengine::core::device_copy(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
}

}  // namespace moengine::core
