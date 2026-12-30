// src/models/inkling2/pretok_inkling2.hpp - Inkling 2 o200k pre-tokenizer.
#pragma once

#include <cstddef>
#include <vector>

namespace moengine::models::inkling2 {

void pretok_inkling2(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace moengine::models::inkling2
