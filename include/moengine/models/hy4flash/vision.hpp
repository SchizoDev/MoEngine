// include/moengine/models/hy4flash/vision.hpp - direct `.safetensors` SigLIP2 vision projector for Hy4.1-flash.
#pragma once

#include "moengine/models/hy4flash/meta.hpp"
#include "moengine/safetensors/reader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace moengine::models::hy4flash {

/// Builds the in-memory clip GGUF (`clip.projector_type = hy_v4_flash`) from the checkpoint's `vit.*` tensors so the
/// shared vision encoder reads the unmodified Hugging Face checkpoint directly (zero GGUF/MMProj sidecar, zero disk
/// writes).  Fails fast when a tensor is missing or has an unexpected dtype/shape.
bool build_vision_mmproj(const Hy4Meta& meta, const safetensors::ShardIndex& index, std::vector<uint8_t>& out,
                         std::string& err);

}  // namespace moengine::models::hy4flash
