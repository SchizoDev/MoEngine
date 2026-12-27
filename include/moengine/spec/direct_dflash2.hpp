// include/moengine/spec/direct_dflash2.hpp - load and validate a direct DFlash 2 block drafter directory
// (`config.json` + `model.safetensors`) into synthesized `meta.dflash2` JSON and a zero-copy `FileRange`.
#pragma once

#include "moengine/core/model_file.hpp"

#include <cstdint>
#include <string>

namespace moengine::spec {

struct DirectDflash2 {
    /// The `meta.dflash2` JSON object (without the `"dflash2":` key).
    std::string meta_json;
    /// The whole `model.safetensors` file, served in place as the `dflash2` section.
    core::FileRange section;
    int64_t layers = 0;
    uint64_t bytes = 0;
    uint64_t tensors = 0;
};

/// Reads `<dir>/config.json` and the header of `<dir>/model.safetensors`; validates the DFlash 2 drafter against the
/// target's hidden width, vocabulary and layer count; and fills `out`. When `allow_last_target` is true (default),
/// target layer IDs may include `target_layers - 1` (e.g. `block_readout` taps); when false (next-layer-input taps),
/// target layer IDs must be strictly `< target_layers - 1`. False with `err` on any mismatch.
bool build_direct_dflash2_shared(const std::string& dir, int64_t target_hidden, int64_t target_vocab,
                                 int64_t target_layers, DirectDflash2& out, std::string& err,
                                 bool allow_last_target = true);

}  // namespace moengine::spec
