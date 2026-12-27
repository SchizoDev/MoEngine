// src/models/qwen4exp/serve/qfn_serve.cpp - Flash-Next's engine handed to the shared server: the slots' sessions, the model they
// belong to, and the checks that run in place of serving.
#include "moengine/model/batch_check.hpp"
#include "moengine/models/qwen4exp/kernels/dec_moe.hpp"
#include "moengine/models/qwen4exp/shared_names.hpp"
#include "../../../program/serve/session_engine.hpp"
#include "qfn_session.hpp"

namespace moengine::models::qwen4exp::serve {

namespace {

// The engine's face as a loaded model: what the shared server asks of a model besides its sessions.  The start itself ran
// before (the engine's own placement of every byte), so plan and attach have nothing left to do.
class QfnModel final : public moengine::model::LoadedModel {
public:
    QfnModel(int64_t n_vocab, int64_t n_embd, int64_t n_layers) {
        desc_.arch = "qwen4exp";
        desc_.n_vocab = n_vocab;
        desc_.n_embd = n_embd;
        desc_.n_layers = n_layers;
    }
    const moengine::model::ModelDesc& desc() const override { return desc_; }
    moengine::model::Result plan(const moengine::model::LoadRequest&, moengine::core::LoadPlan&,
                               std::vector<std::unique_ptr<moengine::model::ModelSession>>&) override {
        return {moengine::model::Status::Error, "qwen4exp starts through its own load"};
    }
    moengine::model::Result attach(const moengine::model::LoadRequest&, std::vector<std::unique_ptr<moengine::model::ModelSession>>&) override {
        return {moengine::model::Status::Error, "qwen4exp starts through its own load"};
    }

private:
    moengine::model::ModelDesc desc_;
};

}  // namespace

int QfnEngine::init_slots() {
    rviews = std::vector<moengine::core::SessionState>((size_t) std::max(o.batch, 1));
    sviews.assign(stages.size(), std::vector<moengine::core::SessionState>((size_t) std::max(o.batch, 1)));
    vis_slot.assign((size_t) std::max(o.batch, 1), SlotVision{});
    commit_open = false;
    // the real MTP drafts in the batch windows (a draft K/V per slot)
    batch_spec = ((mtp_on && mtp.main_store() > 0) || df_on) && o.batch > 0;
    S_all = S;
    bt_draft = 0;
    bt_slotwin = 0;
    bt_dr_off = 0;
    bt_dr_acc = 0;
    // concur9_logit_hash: a hash of the head logits of every accepted row, on stderr
    logit_hash = moengine::core::exp_flag("concur9_logit_hash", 0) != 0;
    // adaptive tier rounds in the batch windows (routing counts from every row of every slot)
    batch_adapt = adapt_fast && !drive.d.usage.empty();
    ba_win = ba_swaps = ba_rounds = ba_swaps_l = ba_rounds_l = ba_h_l = ba_m_l = ba_noplace = 0;
    ba_ms = 0;
    ba_job = false;
    bt_run = bt_commit = bt_wait0 = bt_pool0 = 0;
    bt_miss0 = bt_hits0 = bt_pcie0 = 0;
    bt_windows = bt_rows = bt_tokens = 0;
    bt_start = Clock::now();
    drive.d.plan = ver.plan_sink();
    drive.d.pcie_num = std::max(0, std::min(256, (int) (o.pcie_frac * 256.0 + 0.5)));
    // (the idle link; the windows measure what the copies reach beside the pool)
    drive.d.bus_gbps = main_link_gbps;   // the probe seeds it; the batch windows' own copies then set it (QfnEngine::measure_link)
    ver.set_staged_link(main_link_gbps > 0.0 ? main_link_gbps : moengine::kernels::kStagedLinkGBps);
    return 0;
}

int QfnEngine::serve() {
    const int n = std::max(o.batch, 1);
    moengine::model::Started started;
    started.model = std::make_unique<QfnModel>(n_vocab, g.n_embd, g.n_layers);
    for (int b = 0; b < n; ++b) started.sessions.push_back(std::make_unique<QfnSession>(*this, b));
    const moengine::model::ModelAdapter* adapter = moengine::model::find_adapter("qwen4exp");
    if (adapter == nullptr) {
        moengine::log::error("moengine serve", "the qwen4exp adapter is not registered");
        return 1;
    }
    if (o.diag_batch_check) return batch_check(started);
    const int code = moengine::program::serve::run_session(o, model_file, *adapter, started);
    at_exit();
    return code;
}

// --diag-batch-check: the shared batch check over the slots' sessions (model/batch_check.hpp) in place of serving
int QfnEngine::batch_check(moengine::model::Started& started) {
    if (started.sessions.size() < 2) {
        moengine::log::error("moengine batch", "the batch check needs --max-running 2 or more slots");
        return 1;
    }
    std::vector<moengine::model::ModelSession*> ss;
    for (const auto& s : started.sessions) ss.push_back(s.get());
    const std::vector<int32_t> prompt(o.tokens.begin(), o.tokens.end());
    moengine::model::BatchCheck bc;
    moengine::model::Result r = moengine::model::check_batch(ss.data(), (int) ss.size(), prompt, (int) std::max<int64_t>(o.max_new, 4), n_vocab, bc);
    if (std::string ce; r.ok() && !commit_settle(ce)) r = {moengine::model::Status::Error, ce};
    std::printf("%s", bc.report.c_str());
    std::fflush(stdout);
    moengine::log::info("moengine batch", "%s", bc.report.c_str());
    if (!r.ok()) {
        moengine::log::error("moengine batch", "%s", r.message.c_str());
        return 1;
    }
    std::printf("batch check: %d windows compared, %d differ: %s\n", bc.compared, bc.differ, bc.differ ? "FAILED" : "PASSED");
    return bc.differ ? 1 : 0;
}

}  // namespace moengine::models::qwen4exp::serve
