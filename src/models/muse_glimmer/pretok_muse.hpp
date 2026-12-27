#pragma once

#include <cstddef>
#include <vector>

namespace moengine::models::muse_glimmer {

/// Byte-level BPE pre-tokenizer for Muse Glimmer: the checkpoint's cased-letter expression with contractions and
/// digit runs of one to three digits from the start, implemented by the shared cased pre-tokenizer.
void pretok_muse(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace moengine::models::muse_glimmer
