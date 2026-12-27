#pragma once

#include "moengine/model/adapter.hpp"
#include "moengine/program/options.hpp"

namespace moengine::program::generate {

/// A model served through its sessions, to its exit code.
int run_session_model(moengine::program::CommonOptions& o, const moengine::model::ModelAdapter& adapter);

}  // namespace moengine::program::generate
