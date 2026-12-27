// src/models/qwen4exp/serve/qfn_runtime.hpp - the persistent driver over startup's loaded engine.
#pragma once

#include "moengine/model/stage_tuner.hpp"
#include "moengine/models/qwen4exp/decode/dflash2.hpp"
#include "moengine/models/qwen4exp/shared_names.hpp"
#include "../../../program/serve/state.hpp"
#include "../load/engine_local.hpp"
#include "moengine/program/expert_spill.hpp"
#include "moengine/program/vram_budget.hpp"
#include "moengine/program/grammar/guard.hpp"
#include "moengine/platform/system.hpp"

#include <functional>
#include <optional>

namespace moengine::core {
class ModelFile;
class MtpDrafter;
}  // namespace moengine::core
namespace moengine::kernels { class PleSource; }
namespace moengine::kernels::cpu { class ExpertPool; }
namespace moengine::vision { class CudaEncoder; }

namespace moengine::models::qwen4exp {
struct Options;
namespace serve {

// All engine objects belong to startup and outlive run(). Callbacks borrow the same objects.
struct Context {
    Options& o;
    std::string& ppl_base;
    std::string& ppl_out;
    moengine::core::ModelFile& model_file;
    std::vector<int64_t>& split_at;
    std::vector<int>& split_devs;
    bool& split_same;
    bool& multi_gpu;
    const bool& pipe_want;
    const bool& no_spec;
    std::string& err;
    double& main_link_gbps;
    moengine::core::ModelGeometry& g;
    int64_t& K;
    std::vector<std::pair<int32_t, int32_t>>& profile;
    double& peer_hot_share;
    std::vector<std::pair<int32_t, int32_t>>& profile_loaded;
    const bool& pf_borrow;
    moengine::core::WeightTable& wt;
    int32_t*& d_mrope;
    std::vector<int32_t>& mrope_host;
    std::string& cvec_summary;
    moengine::core::SessionState& ss;
    cudaStream_t& main_stream;
    void* const& main_cs;
    moengine::kernels::PleSource& ple_table;
    moengine::vision::CudaEncoder& vis_enc;
    std::vector<std::unique_ptr<engine_local::GpuStage>>& stages;
    engine_local::GpuStage* const& last_st;
    std::function<int(int64_t)> stage_of;
    std::vector<std::pair<int32_t, int32_t>>& profile_all;
    const int64_t& kv_floor;
    std::vector<std::vector<engine_local::SlotSession>>& bslot_ss;
    std::vector<int64_t>& slot_cap;
    bool& slot0_is_solo;
    moengine::core::MtpDrafter& mtp;
    const bool& mtp_on;
    moengine::core::Dflash2Drafter& dflash2;   ///< the block drafter, in place of the MTP (df_on)
    const bool& df_on;
    const moengine::core::QsaState* const& mtp_kv;
    const int64_t& n_vocab;
    std::optional<moengine::program::grammar::PackVocab>& grammar_vocab;
    moengine::core::NativeHead& native_head;
    moengine::core::NativeHead& mtp_head;
    moengine::core::NativeDense& native_dense;
    moengine::core::FileExpertSource& src;
    moengine::core::ExpertSource*& srcp;
    moengine::core::ExpertCache& xcache;
    moengine::core::PeerExperts& peer;
    std::vector<std::unique_ptr<moengine::core::PeerExperts>>& xpeers;
    engine_local::Drive& drive;
    std::vector<int32_t>& host_res;
    std::function<cudaError_t(int32_t*)> res_put;
    int32_t*& d_res;
    moengine::core::TokenHits& thits;
    const bool& graph_hits;
    int64_t& auto_lend_pct;
    int64_t& auto_ceiling;
    moengine::kernels::cpu::ExpertPool& pool;
    std::vector<std::unique_ptr<engine_local::PromptStage>>& pstages;
    std::function<int64_t()> read_cap;
    const int64_t& kSplitRefCells;
    int64_t& split_hand_rows;
    int64_t& split_chunk_cap;
    int64_t& split_peer_rows;
    std::function<engine_local::SplitPart(int64_t, int64_t, int64_t)> split_part;
    std::function<std::string(int, const std::vector<int>&)> split_layers_text;
    const std::vector<int>& split_cuts;
    moengine::model::StageTuner& split_tuner;
    int& split_stages;
    moengine::program::ExpertSpill& tier_spill;
    std::function<void()> report_expert_tiers;
    moengine::program::KvBudgetPlan kv_budget_plan{};
    bool kv_budget_active = false;
};

// Serves until QUIT or stdin closes; returns the process exit code.
int run(Context& context);

}  // namespace serve
}  // namespace moengine::models::qwen4exp
