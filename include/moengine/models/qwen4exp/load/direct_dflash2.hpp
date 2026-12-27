// include/moengine/models/qwen4exp/load/direct_dflash2.hpp - Qwen4Exp wrapper over shared moengine/spec/direct_dflash2.hpp.
#pragma once

#include "moengine/spec/direct_dflash2.hpp"

#include <cstdint>
#include <string>

namespace moengine::models::qwen4exp::load {

using DirectDflash2 = spec::DirectDflash2;

/// Validates a DFlash 2 drafter directory for Qwen4Exp (next-layer-input taps: target_layer_ids < target_layers - 1).
bool build_direct_dflash2(const std::string& dir, int64_t target_hidden, int64_t target_vocab, int64_t target_layers,
                          DirectDflash2& out, std::string& err);

}  // namespace moengine::models::qwen4exp::load
