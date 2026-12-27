#pragma once

#include <optional>
#include <string>

#include <memory>

namespace moengine::program { struct CommonOptions; }
namespace moengine::model { class ModelAdapter; }

namespace moengine::program::cli {

// Finds the model named by --model and parses the flags into its options object.
std::optional<int> start(int argc, char** argv, std::unique_ptr<CommonOptions>& o, const model::ModelAdapter*& adapter);
std::optional<int> prepare_model_process(const CommonOptions& o);

}  // namespace moengine::program::cli
