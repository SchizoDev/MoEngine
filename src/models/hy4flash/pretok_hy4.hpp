// src/models/hy4flash/pretok_hy4.hpp - Pre-tokenizer matching RadixArk/Hy4.1-flash-NVFP4 tokenizer.json.
#pragma once

#include <cstddef>
#include <vector>

namespace moengine::models::hy4flash {

/// 3-stage Isolated split from Hy4.1-flash tokenizer.json:
///   1. \p{N}{1,3}
///   2. [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+
///   3. [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
void pretok_hy4(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace moengine::models::hy4flash
