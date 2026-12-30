// include/moengine/program/pretok_cased.hpp - public declaration for cased-letter BPE pre-tokenizers (o200k family).
#pragma once

#include <cstddef>
#include <vector>

namespace moengine::program::tokenizer {

struct CasedSplit {
    bool contractions = true;    ///< the (?i:'s|'t|'re|'ve|'m|'ll|'d)? suffix of the letter alternatives
    bool right_digits = false;   ///< digit runs in groups of three from their end
};

/// The byte offsets where the pieces of `text` end.
void pretok_cased(const char* text, size_t size, std::vector<size_t>& ends, const CasedSplit& how);

}  // namespace moengine::program::tokenizer
