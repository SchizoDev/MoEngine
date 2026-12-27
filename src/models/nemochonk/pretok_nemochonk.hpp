#pragma once

#include <cstddef>
#include <vector>

namespace moengine::models::nemochonk {

/// Tekken v15 byte-level pre-tokenizer split: the cased-letter expression (no contractions, right-aligned 3-digit
/// runs), shared with upstream's `pretok_cased`.
void pretok_nemochonk(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace moengine::models::nemochonk
