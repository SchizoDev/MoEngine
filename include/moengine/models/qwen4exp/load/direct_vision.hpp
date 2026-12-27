// moengine/models/qwen4exp/load/direct_vision.hpp - a Qwen4/Qwen3.5 checkpoint's vision tower as the in-memory
// `vision/mmproj` clip GGUF (projector qwen3vl_merger), built directly in memory.
#pragma once

#include "moengine/models/qwen4exp/load/safetensors_source.hpp"
#include "moengine/safetensors/reader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::models::qwen4exp::load {

/// Whether `index` carries any `model.visual.*` (or `model.vision.*`) vision tensor: a text-only checkpoint has none.
bool has_direct_vision(const safetensors::ShardIndex& index);

/// Builds the vision tower's `vision/mmproj` GGUF in `out` from the checkpoint's `model.visual.*` tensors.
/// `found` is false (and `out` empty) when the shards carry no vision tensors; false with `err` when the config or a
/// tensor is malformed.  Nothing is written to disk: the bytes stay in host memory.
bool build_direct_vision(const std::string& dir, const SafetensorsSource& source, const std::string& name,
                         std::vector<uint8_t>& out, bool& found, std::string& err);

}  // namespace moengine::models::qwen4exp::load
