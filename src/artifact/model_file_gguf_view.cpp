// src/artifact/model_file_gguf_view.cpp - see moengine/artifact/model_file_gguf_view.hpp.
//
// The view itself is built by the Core safetensors helper so direct checkpoints keep their in-memory view
// without the optional artifact target; this wrapper is built only with the gguf plugin enabled.
#include "moengine/artifact/model_file_gguf_view.hpp"

#include "moengine/safetensors/virtual_pack.hpp"

namespace moengine::core {

bool register_gguf_view(const ModelFile& file, std::string& err) {
    return safetensors::register_model_view(file, err);
}

}  // namespace moengine::core
