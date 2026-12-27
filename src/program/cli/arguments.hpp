#pragma once

#include <optional>
#include <string>

namespace moengine::program { struct CommonOptions; }
namespace moengine::model { class ModelAdapter; }

namespace moengine::program::cli {

// An exit code for help or an invalid argument; otherwise startup can continue.
std::optional<int> parse_options(int argc, char** argv, CommonOptions& o, const model::ModelAdapter* adapter);

}  // namespace moengine::program::cli
