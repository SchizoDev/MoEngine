#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "moengine/log.hpp"
#include "moengine/model/adapter.hpp"
#include "moengine/models/builtin.hpp"
#include "moengine/program/gpu_select.hpp"
#include "moengine/program/options.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace moengine::program::generate {

namespace cli = moengine::program::cli;

int run(int argc, char** argv) {
    moengine::models::register_builtin_models();
    std::unique_ptr<moengine::program::CommonOptions> options;
    const moengine::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    moengine::program::CommonOptions& common = *options;
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<moengine::program::GpuCard> chosen_cards;
    if (const auto code = cli::select_gpus(common, chosen_cards, adapter)) return *code;
    // ---- where every loader reads from: the sections of the model container file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    if (adapter == nullptr) {
        moengine::log::error("moengine generate", "--model FILE is required");
        return 2;
    }
    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
