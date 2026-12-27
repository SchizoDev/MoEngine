// include/moengine/artifact/model_file_gguf_view.hpp - the GGUF view over a model container's `gguf` section.
//
// `register_gguf_view` makes `GgufFile(model path)` answer with `meta.gguf_kv` and the tensors of `meta.tensors`,
// whose offsets are absolute file offsets, so the loaders that read GGUF tensors in place read them from the model pack
// unchanged.  It lives with the GGUF reader rather than in `core`, keeping `core` free of the container format.
#pragma once

#include "moengine/core/model_file.hpp"

#include <string>

namespace moengine::core {

/// After load_meta: makes `GgufFile(file.path())` serve meta.gguf_kv and the tensors of the `gguf` section.
bool register_gguf_view(const ModelFile& file, std::string& err);

}  // namespace moengine::core
