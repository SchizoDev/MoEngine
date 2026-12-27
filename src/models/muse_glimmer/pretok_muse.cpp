#include "models/muse_glimmer/pretok_muse.hpp"

#include "program/tokenizer/pretok_cased.hpp"

namespace moengine::models::muse_glimmer {

void pretok_muse(const char* text, size_t size, std::vector<size_t>& ends) {
    // The checkpoint tokenizer's pre_tokenizer Split regex: the cased-letter expression with contractions and
    // left-aligned digit runs of one to three digits (src/program/tokenizer/pretok_cased.cpp).
    program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

}  // namespace moengine::models::muse_glimmer
