// src/models/qwen4exp/load/direct_dflash2.cpp - Qwen4Exp wrapper over the shared direct DFlash 2 loader.
#include "moengine/models/qwen4exp/load/direct_dflash2.hpp"

namespace moengine::models::qwen4exp::load {

bool build_direct_dflash2(const std::string& dir, int64_t target_hidden, int64_t target_vocab, int64_t target_layers,
                          DirectDflash2& out, std::string& err) {
    return spec::build_direct_dflash2_shared(dir, target_hidden, target_vocab, target_layers, out, err,
                                      /*allow_last_target=*/false);
}

}  // namespace moengine::models::qwen4exp::load
