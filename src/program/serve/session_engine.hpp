// src/program/serve/session_engine.hpp - serving a model that offers only a ModelSession.
#pragma once

#include "request.hpp"
#include "moengine/model/adapter.hpp"

namespace moengine::program::serve {

/// Serves until QUIT or stdin closes; returns the process exit code.
int run_session(CommonOptions& o, const moengine::core::ModelFile& file, const moengine::model::ModelAdapter& adapter,
                moengine::model::Started& started);

}  // namespace moengine::program::serve
