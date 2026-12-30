// src/models/inkling2/pretok_inkling2.cpp - Inkling 2 o200k pre-tokenizer (matches tokenizer.json regex).
#include "models/inkling2/pretok_inkling2.hpp"

#include "moengine/program/pretok_cased.hpp"

namespace moengine::models::inkling2 {

void pretok_inkling2(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

}  // namespace moengine::models::inkling2
