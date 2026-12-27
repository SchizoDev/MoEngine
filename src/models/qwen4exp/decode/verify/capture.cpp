#include "common.hpp"
#include "moengine/core/load_progress.hpp"
#include "moengine/models/qwen4exp/decode/verify.hpp"
#include "moengine/models/qwen4exp/kernels/slot_modifiers.hpp"
#include "moengine/kernels/pdl.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace moengine::core {
using namespace verify_detail;

// Whether the zero-doorbell graph is right for the next window: only while every expert of [lb_, le_) is in VRAM
// now (the host table is the one the device copy was uploaded from).
void Verifier::refresh_ar() {
    if (!all_resident_ || ar_forced_ || hits_.h_res == nullptr || g_ == nullptr) return;
    const int64_t ne = g_->n_expert;
    const int32_t* r = hits_.h_res + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off == ar_off_) return;
    ar_off_ = off;
    moengine::log::info("moengine verify", "layers [%lld, %lld) %s", (long long) lb_,
                 (long long) (le_ < 0 ? g_->n_layers : le_),
                 off ? "have experts out of VRAM: the doorbell graph runs the windows"
                     : "are 100% VRAM resident again: the zero-doorbell graph");
}

bool Verifier::capture(int T, std::string& err) {
    // a window's graph is recorded either with the slot steering hooks or without them: a table that gained (or lost) its
    // first steering slot invalidates every window graph this verifier holds, and the next window of each width captures
    // it again (once per state, not per window)
    if (moengine::kernels::steering_active() != steer_graph_ || moengine::kernels::lora_active() != lora_graph_ ||
        (lora_graph_ && moengine::kernels::lora_epoch() != lora_epoch_))
        drop_window_graphs();
    cudaGraphExec_t& exec_t = ar_off_ ? exec_nr_[T] : exec_[T];
    bool& stale_t = ar_off_ ? stale_nr_[T] : stale_[T];
    if (exec_t != nullptr && !stale_t) return true;
    const bool pdl_try = moengine::kernels::pdl_requested() && !pdl_off_;
    // a window that does not capture or instantiate with programmatic dependent launch is captured again without it
    auto retry_plain = [&](const std::string& why) {
        moengine::log::warn("moengine verify", "the %d-token window failed with programmatic dependent launch (%s): capturing it without", T,
                     why.c_str());
        (void) cudaGetLastError();
        pdl_off_ = true;
        if (exec_t != nullptr) cudaGraphExecDestroy(exec_t);
        exec_t = nullptr;
        stale_t = false;
        return capture(T, err);
    };
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    pdl_rec_ = pdl_try;
    moengine::kernels::pdl_count() = 0;
    const bool ok = record_window(T, cs_, rerr);
    pdl_rec_ = false;
    const long pdl_n = moengine::kernels::pdl_count();
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        if (pdl_try) return retry_plain(rerr);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        if (pdl_try) return retry_plain(cudaGetErrorString(ce));
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool updated = exec_t != nullptr && stale_t;
    const cudaError_t ie = place_graph(exec_t, stale_t, graph, cudaGraphInstantiateFlagUseNodePriority) ? cudaSuccess : cudaGetLastError();
    cudaGraphDestroy(graph);
    if (ie != cudaSuccess) {
        if (pdl_try) return retry_plain(cudaGetErrorString(ie));
        err = std::string("verify: instantiate: ") + cudaGetErrorString(ie);
        return false;
    }
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const cudaError_t us = cudaStreamSynchronize(cs_);
    if (updated) return true;   // (a graph pointed at another session: no new capture to report)
    if (pdl_try)
        moengine::log::info("moengine verify", "captured the %d-token window (upload %s, sync %s), %ld programmatic "
                             "dependent launches", T, cudaGetErrorString(ue), cudaGetErrorString(us), pdl_n);
    else
        moengine::log::info("moengine verify", "captured the %d-token window (upload %s, sync %s)", T,
                     cudaGetErrorString(ue), cudaGetErrorString(us));
    return true;
}

bool Verifier::place_graph(cudaGraphExec_t& ex, bool& stale, cudaGraph_t graph, unsigned long long flags) {
    if (ex != nullptr && stale) {
        stale = false;
        cudaGraphExecUpdateResultInfo info{};
        if (cudaGraphExecUpdate(ex, graph, &info) == cudaSuccess) return true;
        (void) cudaGetLastError();   // not the same work (the driver says why in info): a new instance
        cudaGraphExecDestroy(ex);
        ex = nullptr;
    }
    stale = false;
    if (ex != nullptr) return true;
    return cudaGraphInstantiateWithFlags(&ex, graph, flags) == cudaSuccess;
}

// The window graphs are recorded in one of two shapes - with the slot steering hooks or without them - so a change of the
// table's steering state cannot reuse them.  Everything that carries a window goes: both doorbell variants, every width,
// every session's own set and every batch row count's (a commit graph steers nothing and stays).  Nothing is in flight
// when this runs (capture happens between windows), and the next window of a width captures it again.
void Verifier::drop_window_graphs() {
    (void) cudaDeviceSynchronize();
    for (auto& e : exec_)
        if (e != nullptr) {
            cudaGraphExecDestroy(e);
            e = nullptr;
        }
    for (auto& e : exec_nr_)
        if (e != nullptr) {
            cudaGraphExecDestroy(e);
            e = nullptr;
        }
    for (auto& kv : solo_sets_) {
        for (auto& e : kv.second.exec)
            if (e != nullptr) cudaGraphExecDestroy(e);
        for (auto& e : kv.second.exec_nr)
            if (e != nullptr) cudaGraphExecDestroy(e);
        kv.second = SoloGraphs{};
    }
    for (auto& kv : exec_bm_)
        if (kv.second != nullptr) cudaGraphExecDestroy(kv.second);
    exec_bm_.clear();
    bm_used_.clear();
    for (bool& s : stale_) s = false;
    for (bool& s : stale_nr_) s = false;
    steer_graph_ = moengine::kernels::steering_active();
    lora_graph_ = moengine::kernels::lora_active();
    lora_epoch_ = moengine::kernels::lora_epoch();
}

}  // namespace moengine::core
