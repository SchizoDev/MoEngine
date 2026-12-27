// Load the control-vector files selected by the CLI.
#pragma once

#include "moengine/models/qwen4exp/shared_names.hpp"
#include <string>

namespace moengine::core {
struct ModelGeometry;
}

namespace moengine::models::qwen4exp {
struct Options;
}

namespace moengine::models::qwen4exp::cli {

bool load_control_vectors(const Options& o, const moengine::core::ModelGeometry& g, std::string& summary,
                          std::string& error);

}  // namespace moengine::models::qwen4exp::cli
