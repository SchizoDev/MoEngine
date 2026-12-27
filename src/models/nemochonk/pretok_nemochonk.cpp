#include "models/nemochonk/pretok_nemochonk.hpp"

#include "program/tokenizer/pretok_cased.hpp"

namespace moengine::models::nemochonk {

void pretok_nemochonk(const char* text, size_t size, std::vector<size_t>& ends) {
    // Tekken v15's config.pattern: the cased-letter split without contractions, digits in groups of three from the
    // run's end (src/program/tokenizer/pretok_cased.cpp).
    program::tokenizer::pretok_cased(text, size, ends, {false, true});
}

}  // namespace moengine::models::nemochonk
